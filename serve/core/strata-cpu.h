/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_STRATA_CPU_H
#define MODELOS_STRATA_CPU_H
#ifdef __KERNEL__
#include <linux/types.h>
typedef u32 mos_u32;
typedef u64 mos_u64;
#else
#include <stdint.h>
typedef uint32_t mos_u32;
typedef uint64_t mos_u64;
#endif
struct mos_strata_expert_format {
	mos_u32 n_embd, n_ff, gu_type, down_type;
	mos_u64 gu_row, down_row, up_offset, down_offset, tail_offset, blob_bytes;
	mos_u64 act_bytes, hidden_bytes;
	mos_u32 hadamard, reserved;
};
struct mos_strata_expert_workspace {
	void *activation_q8;
	void *hidden_q8;
	float *hidden_f32;
	mos_u64 activation_stride, hidden_q8_stride, hidden_f32_stride;
};
#ifdef __cplusplus
extern "C" {
#endif
/* All workspace exists before entering the kernel FPU section. Returns
 * unweighted per-expert outputs; Strata's recorded GPU combine applies routing. */
int mos_strata_expert_nvfp4(const struct mos_strata_expert_format *format,
	const void *blob, const float *activation, unsigned tokens, float *output,
	struct mos_strata_expert_workspace *workspace);
/* Production IQ gate/up + IQ4_NL or Q2_0 down. Q2_0 scratch is 64-byte
 * aligned, with a stride divisible by 64. No rotation is accepted. */
mos_u64 mos_strata_iq_hidden_bytes(mos_u32 down_type, mos_u32 n_ff);
int mos_strata_expert_iq(const struct mos_strata_expert_format *format,
	const void *blob, const float *activation, unsigned tokens, float *output,
	struct mos_strata_expert_workspace *workspace);
/* Production dispatcher quantizes each token once and shares it across experts.
 * Each output row may be noncontiguous; the math is the same production object. */
int mos_strata_expert_iq_quantized(const struct mos_strata_expert_format *,
	const void *,const void *const *,unsigned,float *const *,
	struct mos_strata_expert_workspace *);
/* Row-range entry adapters for the production pool's unchanged row phases. */
int mos_strata_iq_gate_rows(const struct mos_strata_expert_format *,const void *,
 const void *const *,unsigned,float *const *,unsigned,unsigned);
int mos_strata_iq_down_rows(const struct mos_strata_expert_format *,const void *,
 const void *const *,unsigned,float *const *,unsigned,unsigned);
int mos_strata_iq_quant_hidden(const struct mos_strata_expert_format *,const float *,void *);
void mos_strata_q2_down_rows(const void *,mos_u64,int,const void *const *,int,float *const *,int,int);
#ifdef __cplusplus
}
#endif
#endif
