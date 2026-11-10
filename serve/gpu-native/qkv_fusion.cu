// SPDX-License-Identifier: Apache-2.0
// Adapted from SGLang0.5.23 installed kernels/jit/csrc/elementwise/
// qknorm.cuh, rope.cuh and kvcache.cuh. No serving dispatch is defined here.
#include <cuda_bf16.h>
// NVRTC has CUDA builtin types but no host libc include search path.
using int64_t = long long;
using uint64_t = unsigned long long;
union Packed8 {uint4 words; __nv_bfloat16 values[8];};
extern "C" __global__ void qkv_norm_rope_store(
    __nv_bfloat16 *qkv,const __nv_bfloat16 *qw,const __nv_bfloat16 *kw,
    const float *rope,const int64_t *positions,const int64_t *slots,
    __nv_bfloat16 *keys,__nv_bfloat16 *values,unsigned rows,
    uint64_t kv_slots,float epsilon) {
    unsigned lane=threadIdx.x%16;
    unsigned row=blockIdx.x*8+threadIdx.x/16;
    if(row>=rows*(MODEL_QUERY_HEADS+MODEL_KV_HEADS))return;
    unsigned token=row/(MODEL_QUERY_HEADS+MODEL_KV_HEADS),head=row%(MODEL_QUERY_HEADS+MODEL_KV_HEADS);
    auto input=qkv+token*((MODEL_QUERY_HEADS+2*MODEL_KV_HEADS)*MODEL_HEAD_DIM)+head*MODEL_HEAD_DIM+lane*8;
    Packed8 x,w;
    x.words=*reinterpret_cast<const uint4 *>(input);
    w.words=*reinterpret_cast<const uint4 *>((head<MODEL_QUERY_HEADS?qw:kw)+lane*8);
    float part[2]={0.0f,0.0f};
#pragma unroll
    for(unsigned i=0;i<8;i++) {
        float v=__bfloat162float(x.values[i]);
        part[i/4]+=v*v;
    }
#pragma unroll
    for(unsigned mask=8;mask;mask>>=1) {
        part[0]+=__shfl_xor_sync(0xffffffff,part[0],mask,16);
        part[1]+=__shfl_xor_sync(0xffffffff,part[1],mask,16);
    }
    float factor=rsqrtf((part[0]+part[1])/float(MODEL_HEAD_DIM)+epsilon);
    float normalized[8];
#pragma unroll
    for(unsigned i=0;i<8;i++) {
        // Preserve the original norm's intermediate BF16 store, even though
        // this fused kernel does not round-trip through global memory.
        normalized[i]=__bfloat162float(__float2bfloat16_rn(
            __bfloat162float(x.values[i])*factor*__bfloat162float(w.values[i])));
    }
    int64_t position=positions[token],slot=slots[token];
    if(position<0 || position>=MODEL_POSITIONS || slot<0 || uint64_t(slot)>=kv_slots) {
        asm volatile("trap;");return;
    }
#pragma unroll
    for(unsigned i=0;i<8;i++) {
        float other=__shfl_xor_sync(0xffffffff,normalized[i],8,16);
        unsigned dimension=(lane%8)*8+i;
        float cosine=rope[position*MODEL_HEAD_DIM+dimension];
        float sine=rope[position*MODEL_HEAD_DIM+MODEL_HEAD_DIM/2+dimension];
        // The original RoPE rounds the sine product before fusing cosine.
        // Both halves use the same product as the FMA multiplicand; allowing
        // the compiler to select it swaps the high-half rounding order.
        float sine_product=__fmul_rn(other,sine);
        float rotated=__fmaf_rn(normalized[i],cosine,
                               lane<8?-sine_product:sine_product);
        x.values[i]=__float2bfloat16_rn(rotated);
    }
    *reinterpret_cast<uint4 *>(input)=x.words;
    if(head>=MODEL_QUERY_HEADS && slot!=0) {
        *reinterpret_cast<uint4 *>(keys+slot*(MODEL_KV_HEADS*MODEL_HEAD_DIM)+(head-MODEL_QUERY_HEADS)*128+lane*8)=x.words;
        // V is neither normalized nor rotated; copy the original BF16 bytes.
        Packed8 v;v.words=*reinterpret_cast<const uint4 *>(qkv+token*((MODEL_QUERY_HEADS+2*MODEL_KV_HEADS)*MODEL_HEAD_DIM)+(MODEL_QUERY_HEADS+MODEL_KV_HEADS)*MODEL_HEAD_DIM+(head-MODEL_QUERY_HEADS)*128+lane*8);
        *reinterpret_cast<uint4 *>(values+slot*(MODEL_KV_HEADS*MODEL_HEAD_DIM)+(head-MODEL_QUERY_HEADS)*128+lane*8)=v.words;
    }
}
