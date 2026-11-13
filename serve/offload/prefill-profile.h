/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_PREFILL_PROFILE_H
#define MODELOS_PREFILL_PROFILE_H
/* Host-callsite phases, not classifications inferred from kernel names. */
enum {PF_PHASE_SETUP,PF_PHASE_PLE,PF_PHASE_ATTN,PF_PHASE_ROUTE,
 PF_PHASE_SHARED,PF_PHASE_EXPERT,PF_PHASE_COMBINE,PF_PHASES};
/* Diagnostic only. Replace a chain tail's one-word D release with its own
 * four-word timestamp. The host acquire then publishes the ORIGINAL D/value
 * through CAB5, preserving every ring reader and final completion dependency.
 * Keep FE_SYSMEMBAR so prior RAM releases are visible at retirement. */
static inline void prefill_profile_tail(u32 *q,u64 stamp,u32 *w)
{
 u64 done=(u64)q[15]|((u64)q[16]<<32);u32 value=q[17];
 q[9]=(q[9]&~6U)|9U;q[15]=(u32)stamp;q[16]=(u32)(stamp>>32);q[17]=1;
 w[0]=0x20050017;w[1]=(u32)stamp;w[2]=(u32)(stamp>>32);w[3]=1;w[4]=0;w[5]=3;
 w[6]=0x20018000;w[7]=0xcab5;
 w[8]=0x20038090;w[9]=(u32)(done>>32);w[10]=(u32)done;w[11]=value;
 w[12]=0x200180c0;w[13]=(1U<<26)|(1U<<2)|(1U<<3);
}
#endif
