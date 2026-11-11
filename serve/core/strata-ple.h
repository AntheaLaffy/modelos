/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_STRATA_PLE_H
#define MODELOS_STRATA_PLE_H
#include "strata-cpu.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Existing Strata hash/history convention and IQ4_NL table decoder. Call in an
 * FPU section: even host integer helpers may use vector registers for copies. */
int mos_strata_ple_rows(const int *,int *,mos_u32,mos_u32 *);
void mos_strata_ple_decode_iq4(const unsigned char *,float *);
/* Existing production QSA step function plus Verifier's host position staging. */
int mos_strata_token_stage(int *,int *,int *,mos_u32,int,mos_u64,const mos_u64 *);
int mos_strata_tokens_stage(int *,int *,int *,mos_u32,const int *,mos_u32,mos_u64,const mos_u64 *);
int mos_strata_commit_stage(int *,mos_u32,mos_u32,mos_u64);
/* One position per row (a window whose rows belong to different slots): tokens, steps, token-major positions. */
int mos_strata_rows_stage(int *,int *,int *,mos_u32,const int *,mos_u32,const mos_u64 *,const mos_u64 *);
#ifdef __cplusplus
}
#endif
#endif
