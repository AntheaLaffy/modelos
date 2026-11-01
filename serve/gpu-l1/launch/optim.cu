// SPDX-License-Identifier: MIT
// Ordinary CUDA source: tiled online softmax, BF16 WMMA, and block-table KV.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <mma.h>
using namespace nvcuda;
extern "C" __global__ void optim_init(unsigned *q) {
 unsigned d=threadIdx.x;float *f=(float *)q;
 for(unsigned t=0;t<32;t++) {
  float k=(int((t+d)%11)-5)*.125f,v=(int(t%7)-3)*.125f+(int(d%5)-2)*.0625f;
  f[2048+t*32+d]=k;f[3072+t*32+d]=v;
  unsigned p=q[64+t/8]*8+t%8;f[4096+p*32+d]=k;f[5120+p*32+d]=v;
 }
}
extern "C" __global__ void optim_tensor(unsigned *q) {
 __shared__ __nv_bfloat16 a[256],b[256];unsigned lane=threadIdx.x;
 for(unsigned i=lane;i<256;i+=32){a[i]=__float2bfloat16(float(int((i/16+i%16)%3)-1)*float(q[69]));b[i]=__float2bfloat16(float(int((i/16+i%16)%5)-2));}
 __syncthreads();wmma::fragment<wmma::matrix_a,16,16,16,__nv_bfloat16,wmma::row_major> af;
 wmma::fragment<wmma::matrix_b,16,16,16,__nv_bfloat16,wmma::col_major> bf;
 wmma::fragment<wmma::accumulator,16,16,16,float> cf;
 wmma::load_matrix_sync(af,a,16);wmma::load_matrix_sync(bf,b,16);wmma::fill_fragment(cf,0.f);wmma::mma_sync(cf,af,bf,cf);
 wmma::store_matrix_sync((float *)(q+256),cf,16,wmma::mem_row_major);
}
__device__ void attention(unsigned *q,bool paged) {
 __shared__ float k[8][32],v[8][32];unsigned d=threadIdx.x;float *f=(float *)q;
 float query=(int(d%3)-1)*.25f,maximum=-1.e30f,denom=0.f,acc=0.f;
 for(unsigned tile=0;tile<4;tile++) {
  for(unsigned i=0;i<8;i++){unsigned t=tile*8+i,p=paged?q[64+t/8]*8+t%8:t;k[i][d]=f[(paged?4096:2048)+p*32+d];v[i][d]=f[(paged?5120:3072)+p*32+d];}
  __syncthreads();
  for(unsigned i=0;i<8;i++){
   float dot=query*k[i][d];for(int delta=16;delta;delta/=2)dot+=__shfl_down_sync(0xffffffff,dot,delta);dot=__shfl_sync(0xffffffff,dot,0)*.1767766952966369f;
   float next=fmaxf(maximum,dot),alpha=expf(maximum-next),beta=expf(dot-next);
   acc=acc*alpha+v[i][d]*beta;denom=denom*alpha+beta;maximum=next;
  }
  __syncthreads();
 }
 f[(paged?800:700)+d]=acc/denom;
}
extern "C" __global__ void optim_flash(unsigned *q){attention(q,false);}
extern "C" __global__ void optim_paged(unsigned *q){attention(q,true);}
extern "C" __global__ void optim_stream(unsigned *q) {
 unsigned lane=threadIdx.x;unsigned long long start=clock64(),now=start;
 if(!lane){asm volatile("mov.u64 %0, %%globaltimer;":"=l"(*(unsigned long long *)(q+12)));}
 while(now-start<20000000ULL){now=clock64();}
 q[128+lane]=q[70]*1000+lane;
 if(!lane){asm volatile("mov.u64 %0, %%globaltimer;":"=l"(*(unsigned long long *)(q+14)));}
}
