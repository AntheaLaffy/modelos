// SPDX-License-Identifier: MIT
// Model-specialized host glue. Every quantizer and gate/up/down computation is
// linked from pinned Strata/ggml production code, without editing those files.
#include "strata-cpu.h"
#include "strata/kernels/cpu/nvfp4_avx2.hpp"
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#include <cstring>

extern "C" void quantize_row_q8_0(const float *, void *, long long);

extern "C" int mos_strata_expert_nvfp4(const mos_strata_expert_format *f,
    const void *blob, const float *activation, unsigned nt, float *output,
    mos_strata_expert_workspace *w)
{
    using namespace strata::kernels::cpu;
    if (!f || !blob || !activation || !output || !w || !w->activation_q8 ||
        !w->hidden_q8 || !w->hidden_f32 || nt<1 || nt>8 ||
        f->gu_type!=40 || f->down_type!=40 || f->hadamard || !f->n_embd || !f->n_ff ||
        f->n_embd>4096 || f->n_ff>4096 ||
        !nvfp4_256_fits((int)f->n_embd) || !nvfp4_256_fits((int)f->n_ff))
        return -22;
    if (f->gu_row!=(f->n_embd/QK_NVFP4)*sizeof(block_nvfp4) ||
        f->down_row!=(f->n_ff/QK_NVFP4)*sizeof(block_nvfp4) ||
        f->act_bytes!=(f->n_embd/QK8_0)*sizeof(block_q8_0) ||
        f->hidden_bytes!=(f->n_ff/QK8_0)*sizeof(block_q8_0) ||
        w->activation_stride<f->act_bytes || w->hidden_q8_stride<f->hidden_bytes ||
        w->hidden_f32_stride<(mos_u64)f->n_ff*sizeof(float) ||
        f->up_offset!=f->gu_row*f->n_ff ||
        f->down_offset!=2*f->up_offset ||
        f->tail_offset!=f->down_offset+f->down_row*f->n_embd ||
        f->blob_bytes!=f->tail_offset+4*sizeof(float))
        return -22;
    const void *act[8], *hidden[8];
    float *ff[8], *result[8];
    float scale[3];
    std::memcpy(scale,(const char *)blob+f->tail_offset,sizeof(scale));
    for (unsigned t=0;t<nt;t++) {
        void *q=(char *)w->activation_q8+t*w->activation_stride;
        quantize_row_q8_0(activation+(mos_u64)t*f->n_embd,q,f->n_embd);
        act[t]=q;
        ff[t]=(float *)((char *)w->hidden_f32+t*w->hidden_f32_stride);
        hidden[t]=(char *)w->hidden_q8+t*w->hidden_q8_stride;
        result[t]=output+(mos_u64)t*f->n_embd;
    }
    nvfp4_256_gu_rows((const uint8_t *)blob,f->gu_row,f->up_offset,(int)f->n_embd,
                     act,(int)nt,ff,0,(int)f->n_ff,scale[0],scale[1]);
    for (unsigned t=0;t<nt;t++)
        quantize_row_q8_0(ff[t],const_cast<void *>(hidden[t]),f->n_ff);
    nvfp4_256_rows((const uint8_t *)blob+f->down_offset,f->down_row,(int)f->n_ff,
                  hidden,(int)nt,result,0,(int)f->n_embd,scale[2]);
    return 0;
}

#include "strata/kernels/cpu/iq_avx2.hpp"
#include "strata/kernels/cpu/expert.hpp"

// Host ISA policy, not arithmetic: the same fixed AVX2/no-gather variant is
// selected in the Linux component control. No thread-local CPUID cache is
// imported into ring 0. The worker checks AVX2/FMA/F16C before accepting work.
namespace strata::kernels::cpu {
int iq256_gather_setting() { return 0; }
bool cpu_gather_fast_here() { return false; }
}

extern "C" mos_u64 mos_strata_iq_hidden_bytes(mos_u32 down_type, mos_u32 n_ff)
{
    using namespace strata::kernels::cpu;
    if (!n_ff || n_ff>4096) return 0;
    if (down_type==20 && n_ff%QK8_0==0)
        return (n_ff/QK8_0)*sizeof(block_q8_0);
    if (down_type==42 && n_ff<=H && n_ff%QK==0)
        return sizeof(ActQ);
    return 0;
}

static int mos_strata_iq_valid(const mos_strata_expert_format *f,const void *blob,unsigned nt,mos_strata_expert_workspace *w)
{
    using namespace strata::kernels::cpu;
    if (!f || !blob || !w ||
        !w->hidden_q8 || !w->hidden_f32 || nt<1 || nt>8 || f->hadamard ||
        !mos_strata_iq_hidden_bytes(f->down_type,f->n_ff) || !f->n_embd || !f->n_ff ||
        f->n_embd>4096 || f->n_ff>4096 || f->n_embd%QK_K || f->n_ff%QK4_NL)
        return -22;
    size_t block;
    switch (f->gu_type) {
    case 16: block=sizeof(block_iq2_xxs); break;
    case 17: block=sizeof(block_iq2_xs); break;
    case 18: block=sizeof(block_iq3_xxs); break;
    case 21: block=sizeof(block_iq3_s); break;
    case 22: block=sizeof(block_iq2_s); break;
    case 23: block=sizeof(block_iq4_xs); break;
    default: return -22;
    }
    if (f->gu_row!=(f->n_embd/QK_K)*block ||
        f->down_row!=(f->down_type==20 ? (f->n_ff/QK4_NL)*sizeof(block_iq4_nl) :
                       (f->n_ff/QK)*sizeof(block_q2_0)) ||
        f->act_bytes!=(f->n_embd/QK_K)*sizeof(block_q8_K) ||
        f->hidden_bytes!=mos_strata_iq_hidden_bytes(f->down_type,f->n_ff) ||
        w->hidden_q8_stride<f->hidden_bytes ||
        w->hidden_f32_stride<(mos_u64)f->n_ff*sizeof(float) ||
        f->up_offset!=f->gu_row*f->n_ff || f->down_offset!=2*f->up_offset ||
        f->tail_offset || f->blob_bytes!=f->down_offset+f->down_row*f->n_embd)
        return -22;
    // ActQ has over-aligned fields. The Instance reserves aligned scratch before
    // entering the FPU section; no placement/new or allocation on this path.
    if (f->down_type==42 && (((mos_u64)w->hidden_q8&63) || (w->hidden_q8_stride&63)))
        return -22;
    return 0;
}

extern "C" int mos_strata_expert_iq_quantized(const mos_strata_expert_format *f,
    const void *blob,const void *const *act,unsigned nt,float *const *result,
    mos_strata_expert_workspace *w)
{
    using namespace strata::kernels::cpu;
    int valid=mos_strata_iq_valid(f,blob,nt,w);
    if (valid || !act || !result) return valid?valid:-22;
    const void *hidden[8];float *ff[8];
    for (unsigned t=0;t<nt;t++) {
        if (!act[t] || !result[t]) return -22;
        ff[t]=(float *)((char *)w->hidden_f32+t*w->hidden_f32_stride);
        hidden[t]=(char *)w->hidden_q8+t*w->hidden_q8_stride;
    }
    // Reuse the production exact singleton entry only for its supported types;
    // IQ4_XS has only the production multi-token entry (also accepts nt=1).
    if (nt==1 && f->gu_type!=23)
        iq256_gu_rows_exact_one(f->gu_type,(const uint8_t *)blob,f->gu_row,
                               f->up_offset,(int)f->n_embd,act[0],ff[0],0,(int)f->n_ff);
    else
        iq256_gu_rows_v(0,f->gu_type,(const uint8_t *)blob,f->gu_row,
                        f->up_offset,(int)f->n_embd,act,(int)nt,ff,0,(int)f->n_ff);
    if (f->down_type==42) {
        const ActQ *a2[8];
        for (unsigned t=0;t<nt;t++) {
            auto *q=(ActQ *)const_cast<void *>(hidden[t]);
            act_quant_q8_1_avx2(ff[t],(int)f->n_ff,*q);
            a2[t]=q;
        }
        // Existing legacy (bit-plane disabled), AVX2/no-VNNI production path.
        q2_0_gguf_rows_multi_avx2_v(false,(const uint8_t *)blob+f->down_offset,
            f->down_row,(int)(f->n_ff/QK),a2,(int)nt,result,0,(int)f->n_embd);
    } else {
        for (unsigned t=0;t<nt;t++)
            quantize_row_q8_0(ff[t],const_cast<void *>(hidden[t]),f->n_ff);
        iq4nl256_down_rows_v(0,(const uint8_t *)blob+f->down_offset,f->down_row,
                             (int)f->n_ff,hidden,(int)nt,result,0,(int)f->n_embd);
    }
    return 0;
}

extern "C" int mos_strata_expert_iq(const mos_strata_expert_format *f,
    const void *blob,const float *activation,unsigned nt,float *output,
    mos_strata_expert_workspace *w)
{
    using namespace strata::kernels::cpu;
    int valid=mos_strata_iq_valid(f,blob,nt,w);
    if (valid || !activation || !output || !w->activation_q8 || w->activation_stride<f->act_bytes)
        return valid?valid:-22;
    const void *act[8];float *result[8];
    for (unsigned t=0;t<nt;t++) {
        void *q=(char *)w->activation_q8+t*w->activation_stride;
        q8k_quant_avx2(activation+(mos_u64)t*f->n_embd,q,f->n_embd);
        act[t]=q;result[t]=output+(mos_u64)t*f->n_embd;
    }
    return mos_strata_expert_iq_quantized(f,blob,act,nt,result,w);
}

// Expose the same production row kernels to Strata's own row-task planner.
// Bounds and format admission are host glue; no arithmetic is implemented here.
extern "C" int mos_strata_iq_gate_rows(const mos_strata_expert_format *f,const void *blob,
 const void *const *act,unsigned nt,float *const *ff,unsigned r0,unsigned r1)
{
 using namespace strata::kernels::cpu;
 if(!f || !blob || !act || !ff || !nt || nt>8 || r0>r1 || r1>f->n_ff || f->hadamard)return -22;
 if(nt==1 && f->gu_type!=23)
  iq256_gu_rows_exact_one(f->gu_type,(const uint8_t *)blob,f->gu_row,f->up_offset,(int)f->n_embd,act[0],ff[0],r0,r1);
 else iq256_gu_rows_v(0,f->gu_type,(const uint8_t *)blob,f->gu_row,f->up_offset,(int)f->n_embd,act,(int)nt,ff,r0,r1);
 return 0;
}
extern "C" int mos_strata_iq_quant_hidden(const mos_strata_expert_format *f,const float *ff,void *out)
{
 using namespace strata::kernels::cpu;
 if(!f || !ff || !out || f->hadamard)return -22;
 if(f->down_type==42)act_quant_q8_1_avx2(ff,(int)f->n_ff,*(ActQ *)out);
 else if(f->down_type==20)quantize_row_q8_0(ff,out,f->n_ff);
 else return -22;
 return 0;
}
extern "C" void mos_strata_q2_down_rows(const void *blob,mos_u64 row,int blocks,
 const void *const *act,int nt,float *const *out,int r0,int r1)
{
 using namespace strata::kernels::cpu;
 const ActQ *a[8];for(int t=0;t<nt;t++)a[t]=(const ActQ *)act[t];
 q2_0_gguf_rows_multi_avx2_v(false,(const uint8_t *)blob,row,blocks,a,nt,out,r0,r1);
}
extern "C" int mos_strata_iq_down_rows(const mos_strata_expert_format *f,const void *blob,
 const void *const *act,unsigned nt,float *const *out,unsigned r0,unsigned r1)
{
 using namespace strata::kernels::cpu;
 if(!f || !blob || !act || !out || !nt || nt>8 || r0>r1 || r1>f->n_embd || f->hadamard)return -22;
 if(f->down_type==42)mos_strata_q2_down_rows((const char *)blob+f->down_offset,f->down_row,(int)(f->n_ff/QK),act,nt,out,r0,r1);
 else if(f->down_type==20)iq4nl256_down_rows_v(0,(const uint8_t *)blob+f->down_offset,f->down_row,(int)f->n_ff,act,(int)nt,out,r0,r1);
 else return -22;
 return 0;
}
