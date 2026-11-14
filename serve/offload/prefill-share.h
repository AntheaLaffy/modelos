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
  numerator=g;denominator=c+g;
  if(numerator*10>denominator*9){numerator=9;denominator=10;}
  if(numerator*20<denominator){numerator=1;denominator=20;}
 }
 u32 take=(u32)(((u64)streamed*numerator+denominator/2)/denominator);
 return take<candidates?take:candidates;
}
/* Strata prefill.cpp:3826/3888: compare whole eligible-layer wall cost,
 * not c against g. Keep five shared/unshared ratios in fixed-point ppm;
 * no floating point in the owner. Layer order excludes cross-chunk pairs. */
struct prefill_share_gate {
 u64 layers,last_ns,ratio[5];
 u32 first_layer1,last_arm,last_layer,nratio,on;
};
static inline u32 prefill_share_arm(struct prefill_share_gate *s,u32 layer)
{
 u64 i=s->layers++;
 if(!s->first_layer1)s->first_layer1=layer+1;
 return s->nratio<3?(i&1):((i%29==0)!=s->on);
}
static inline void prefill_share_wall(struct prefill_share_gate *s,u32 layer,
 u32 arm,u64 ns,u32 streamed)
{
 if(!streamed||!ns||layer+1==s->first_layer1)return;
 u64 w=ns/streamed;
 if(!w)return;
 if(s->last_arm&&s->last_arm!=arm&&layer>s->last_layer) {
  u64 ratio=arm==2?w*1000000/s->last_ns:s->last_ns*1000000/w;
  for(u32 i=0;i<4;i++)s->ratio[i]=s->ratio[i+1];
  s->ratio[4]=ratio;
  if(s->nratio<5)s->nratio++;
  u64 v[5];
  for(u32 i=0;i<s->nratio;i++) {
   u64 r=s->ratio[5-s->nratio+i];u32 j=i;
   while(j&&v[j-1]>r){v[j]=v[j-1];j--;}v[j]=r;
  }
  s->on=v[s->nratio/2]<1000000; /* upper median, including even counts */
 }
 s->last_arm=arm;s->last_layer=layer;s->last_ns=w;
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
/* A fully fenced disk epoch no longer borrows either preceding ring half.
 * The first two groups need no prior reader; later groups wait on q-2. */
static inline u32 prefill_ring_reuse_wait(u32 group,u32 epoch)
{return group>=epoch&&group-epoch>=2?group-1:0;}
/* NVIDIA QMDv5 RELEASE_ENABLE(1), ONE_WORD, FE_SYSMEMBAR and semaphore1.
 * A secondary gather completion survives the normal chain's removal of
 * release0. The last ring reader finishes here; MMQ reads compact group
 * storage and the existing dependent chain still orders those products. */
static inline void prefill_ring_release(u32 *q,u64 address,u32 value)
{
 q[9]=(q[9]&~(0xffffU<<16))|(11U<<16);
 q[24]=(u32)address;q[25]=(u32)(address>>32);q[26]=value;q[27]=0;
}
/* Completion timestamp on a FREE secondary release. FOUR_WORDS writes
 * payload1 and the GPU time at+8; FE_SYS retains host visibility. Never
 * overwrite a gather's ring release, or change the primary D publication. */
static inline int prefill_qmd_stamp(u32 *q,u64 address)
{
 if(!q||!address||(address&15)||address>=(1ULL<<57)||(q[9]&(1U<<16)))return -22;
 q[9]=(q[9]&~(0xffffU<<16))|(9U<<16);
 q[24]=(u32)address;q[25]=(u32)(address>>32);q[26]=1;q[27]=0;
 return 0;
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
