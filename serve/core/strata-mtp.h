/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_STRATA_MTP_H
#define MODELOS_STRATA_MTP_H
#include "strata-cpu.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Production MtpDrafter host staging only. Buffers belong to the captured
 * drafter; arithmetic and draft selection remain production GPU graphs.
 * Use an FPU section, as the compiler can vectorize integer buffer writes. */
int mos_strata_mtp_stage(int *,int *,int *,int *,int *,int *,mos_u32,
                        mos_u32,const int *,mos_u32,mos_u64,mos_u32,mos_u32);
int mos_strata_mtp_prefill_stage(int *,int *,int *,mos_u32,
                                const int *,mos_u32,mos_u64);
int mos_strata_mtp_accept(const int *,const int *,mos_u32,mos_u32);
#ifdef __cplusplus
}
#endif
#endif
