/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_PREFILL_RING_H
#define MODELOS_PREFILL_RING_H
#include "../core/core.h"
/* Two staging halves, one 16-Expert group per half. A gather copies its
 * blobs to separate product buffers, so later products no longer read it. */
#define MOS_PREFILL_RING_GROUPS 32U
struct mos_prefill_ring {
 u32 wait,count;
 u32 *gather[MOS_PREFILL_RING_GROUPS];
};
static inline u32 mos_prefill_ring_wait(u32 group)
{return group>=2?group-1:0;}
static inline int mos_prefill_ring_mark(struct mos_prefill_ring *r,u32 *qmd)
{
 if(!qmd)return -22;
 if(r->count==MOS_PREFILL_RING_GROUPS)return -28;
 r->gather[r->count++]=qmd;return 0;
}
/* Chaining clears intermediate releases. Restore these after the complete
 * chain is built and before its descriptor upload. The existing tail release
 * remains the graph completion fence. This is the production QMDv5 release0
 * port, also used by the timestamp path; no kernel code is changed. */
static inline int mos_prefill_ring_arm(struct mos_prefill_ring *r,u64 address)
{
 if(!address||(address&3)||address>=1ULL<<40)return -22;
 for(u32 i=0;i<r->count;i++) {
  u32 *q=r->gather[i];q[9]|=1;
  q[15]=(u32)address;q[16]=(u32)(address>>32);q[17]=i+1;
 }
 return 0;
}
#endif
