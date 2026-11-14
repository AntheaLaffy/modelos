/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_PREFILL_SHARE_H
#define MODELOS_PREFILL_SHARE_H
/* Host policy parameters and CE ring geometry. The device consumes the
 * take table; stable Expert selection is composed in Flash's Rust module. */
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
static inline u32 prefill_ring_slot(u32 group,u32 within,u32 capacity,u32 group_size)
{
 return (group%(capacity/group_size))*group_size+within;
}
/* A fully fenced disk epoch no longer borrows either preceding ring half.
 * The first two groups need no prior reader; later groups wait on q-2. */
static inline u32 prefill_ring_reuse_wait(u32 group,u32 epoch)
{return group>=epoch&&group-epoch>=2?group-1:0;}
#endif
