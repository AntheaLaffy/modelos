/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_PREFILL_SHARE_H
#define MODELOS_PREFILL_SHARE_H
/* Host policy/CE methods only. Strata's auto split uses per-Expert times,
 * a quarter EMA, an initial half share, and the least-token stable Experts.
 */
static inline u64 prefill_share_ema(u64 previous,u64 sample)
{
 return previous?(3*previous+sample+2)/4:sample;
}
static inline u32 prefill_share_take(u64 c,u64 g,u32 streamed,u32 candidates)
{
 u64 numerator=1,denominator=2;
 if(c&&g) {
  if(c>=g)return 0;
  numerator=g;denominator=c+g;
  if(numerator*10>denominator*9){numerator=9;denominator=10;}
  if(numerator*20<denominator){numerator=1;denominator=20;}
 }
 u32 take=(u32)(((u64)streamed*numerator+denominator/2)/denominator);
 return take<candidates?take:candidates;
}
struct prefill_share_choice {u32 experts,rows;};
static inline struct prefill_share_choice prefill_share_pick(const u32 *candidate,
 const u32 *counts,u32 n,u32 take,u32 row_capacity,u32 *selected)
{
 struct prefill_share_choice result={0};
 /* MAXT=8 in Strata's CPU Expert implementation; ties keep Expert-id order. */
 for(u32 tokens=1;tokens<=8&&result.experts<take;tokens++)
  for(u32 i=0;i<n&&result.experts<take;i++) {
   u32 e=candidate[i];
   if(counts[e]!=tokens||tokens>row_capacity-result.rows)continue;
   selected[e]=1;result.experts++;result.rows+=tokens;
  }
 return result;
}
static inline u32 prefill_ring_slot(u32 group,u32 within,u32 capacity,u32 group_size)
{
 return (group%(capacity/group_size))*group_size+within;
}
/* CAB5 NONE+SYS-flushing timestamp release, same CE semaphore method as UVM.
 * A following host acquire orders the compute stream after this marker.
 * address names a private mapped16-byte semaphore, payload1, timestamp+8.
 */
static inline void prefill_share_stamp_words(u64 address,u32 *w)
{
 w[0]=0x20018000;w[1]=0xcab5;
 w[2]=0x20038090;w[3]=(u32)(address>>32);w[4]=(u32)address;w[5]=1;
 w[6]=0x200180c0;w[7]=(1U<<26)|(1U<<2)|(2U<<3);
}
#endif
