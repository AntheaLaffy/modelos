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

// Host ISA policy, not arithmetic: the same fixed AVX2/no-gather variant is
// selected in the Linux component control. No thread-local CPUID cache is
// imported into ring 0. The worker checks AVX2/FMA/F16C before accepting work.
namespace strata::kernels::cpu {
int iq256_gather_setting() { return 0; }
bool cpu_gather_fast_here() { return false; }
}

extern "C" int mos_strata_expert_iq4nl(const mos_strata_expert_format *f,
    const void *blob, const float *activation, unsigned nt, float *output,
    mos_strata_expert_workspace *w)
{
    using namespace strata::kernels::cpu;
    if (!f || !blob || !activation || !output || !w || !w->activation_q8 ||
        !w->hidden_q8 || !w->hidden_f32 || nt<1 || nt>8 || f->hadamard ||
        f->down_type!=20 || !f->n_embd || !f->n_ff ||
        f->n_embd>4096 || f->n_ff>4096 || f->n_embd%QK_K || f->n_ff%QK4_NL)
        return -22;
    size_t block;
    switch (f->gu_type) {
    case 16: block=sizeof(block_iq2_xxs); break;
    case 17: block=sizeof(block_iq2_xs); break;
    case 18: block=sizeof(block_iq3_xxs); break;
    case 21: block=sizeof(block_iq3_s); break;
    case 22: block=sizeof(block_iq2_s); break;
    default: return -22;
    }
    if (f->gu_row!=(f->n_embd/QK_K)*block ||
        f->down_row!=(f->n_ff/QK4_NL)*sizeof(block_iq4_nl) ||
        f->act_bytes!=(f->n_embd/QK_K)*sizeof(block_q8_K) ||
        f->hidden_bytes!=(f->n_ff/QK8_0)*sizeof(block_q8_0) ||
        w->activation_stride<f->act_bytes || w->hidden_q8_stride<f->hidden_bytes ||
        w->hidden_f32_stride<(mos_u64)f->n_ff*sizeof(float) ||
        f->up_offset!=f->gu_row*f->n_ff || f->down_offset!=2*f->up_offset ||
        f->tail_offset || f->blob_bytes!=f->down_offset+f->down_row*f->n_embd)
        return -22;
    const void *act[8], *hidden[8];
    float *ff[8], *result[8];
    for (unsigned t=0;t<nt;t++) {
        void *q=(char *)w->activation_q8+t*w->activation_stride;
        q8k_quant_avx2(activation+(mos_u64)t*f->n_embd,q,f->n_embd);
        act[t]=q;
        ff[t]=(float *)((char *)w->hidden_f32+t*w->hidden_f32_stride);
        hidden[t]=(char *)w->hidden_q8+t*w->hidden_q8_stride;
        result[t]=output+(mos_u64)t*f->n_embd;
    }
    // Preserve production singleton rounding; multi-token calls reuse its
    // existing weight-sharing implementation, with no new gate/up/down code.
    if (nt==1)
        iq256_gu_rows_exact_one(f->gu_type,(const uint8_t *)blob,f->gu_row,
                               f->up_offset,(int)f->n_embd,act[0],ff[0],0,(int)f->n_ff);
    else
        iq256_gu_rows_v(0,f->gu_type,(const uint8_t *)blob,f->gu_row,
                        f->up_offset,(int)f->n_embd,act,(int)nt,ff,0,(int)f->n_ff);
    for (unsigned t=0;t<nt;t++)
        quantize_row_q8_0(ff[t],const_cast<void *>(hidden[t]),f->n_ff);
    iq4nl256_down_rows_v(0,(const uint8_t *)blob+f->down_offset,f->down_row,
                         (int)f->n_ff,hidden,(int)nt,result,0,(int)f->n_embd);
    return 0;
}
