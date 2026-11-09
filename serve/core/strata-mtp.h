/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_MTP_INPUTS_H
#define MODELOS_MTP_INPUTS_H
#include "strata-cpu.h"
/* Image-owned mapped input views. Every count comes from its allocation;
 * the owner retains them through draft/prefill graph completion. */
struct mos_mtp_inputs {
 int *tokens,*steps,*positions,*row,*drafts,*force;
 mos_u64 token_bytes,step_bytes,position_bytes,row_bytes,draft_bytes,force_bytes;
 mos_u64 context;
 mos_u32 max_rows,heads;
};
#ifdef __cplusplus
extern "C" {
#endif
/* Source-native staging from Strata MtpDrafter. Catch up only the accepted
 * prefix, then draft from its final residual/token pair. No CUDA/RM call,
 * allocation, inferred device fence or replacement draft arithmetic. */
int mos_mtp_stage(const struct mos_mtp_inputs *,const int *sampled,
 mos_u32 verified_rows,mos_u32 kept,mos_u64 position,mos_u32 draft_steps);
int mos_mtp_prompt_stage(const struct mos_mtp_inputs *,const int *next_tokens,
 mos_u32 rows,mos_u64 position);
#ifdef __cplusplus
}
#endif
#endif
