/* SPDX-License-Identifier: MIT */
/* CPU tests of production share policy/ring geometry and CE marker encoding. */
#include <assert.h>
#include <stdint.h>
typedef uint32_t u32;typedef uint64_t u64;
#include "../offload/prefill-share.h"
int main(void) {
 assert(prefill_share_take(47900,159000,100,100)==77);
 /* A slower CPU can still help concurrently. The separate wall gate decides. */
 assert(prefill_share_take(159000,47900,100,100)==23);
 assert(prefill_share_take(100,100,100,100)==50);
 assert(prefill_share_take(0,0,100,100)==50);
 assert(prefill_share_take(1,999,100,100)==90);
 assert(prefill_share_take(47900,159000,100,12)==12);
 assert(prefill_share_ema(0,100)==100 && prefill_share_ema(100,200)==125);
 struct prefill_share_gate gate={0};
 for(u32 l=0;l<=4;l++) {
  u32 arm=prefill_share_arm(&gate,l);
  assert(arm==(l&1));
  prefill_share_wall(&gate,l,arm?2:1,arm?5000:10000,100);
 }
 assert(gate.nratio==3 && gate.on && gate.last_ns==100);
 /* Once learned: keep sharing, but probe the other arm every29 layers. */
 for(u32 l=5;l<=30;l++)assert(prefill_share_arm(&gate,l)==(l!=29));
 u32 previous=gate.nratio;
 prefill_share_wall(&gate,0,2,1,100); /* first eligible layer is always cold */
 assert(gate.nratio==previous);
 prefill_share_wall(&gate,1,2,15000,100); /* new chunk: no cross-chunk ratio */
 assert(gate.nratio==previous && gate.last_layer==1);
 for(u32 l=2;l<=8;l++)prefill_share_wall(&gate,l,(l&1)?2:1,(l&1)?15000:10000,100);
 assert(gate.nratio==5 && !gate.on);
 struct prefill_share_gate upper={.first_layer1=100};
 prefill_share_wall(&upper,1,1,10000,100);
 prefill_share_wall(&upper,2,2,5000,100);
 assert(upper.on);
 prefill_share_wall(&upper,3,1,2500,100);
 assert(upper.nratio==2 && !upper.on); /* upper median(.5,2), not their mean */
 prefill_share_wall(&upper,4,2,0,0);assert(upper.nratio==2);
 u32 candidate[]={0,1,2,3,4},counts[]={3,1,2,1,9},selected[5]={0};
 struct prefill_share_choice c=prefill_share_pick(candidate,counts,5,3,10,selected);
 assert(c.experts==3 && c.rows==4 && !selected[0] && selected[1] && selected[2] && selected[3] && !selected[4]);
 u32 limited[5]={0};c=prefill_share_pick(candidate,counts,5,5,3,limited);
 assert(c.experts==2 && c.rows==2 && limited[1] && limited[3]);
 for(u32 group=0;group<32;group++)for(u32 i=0;i<16;i++) {
  u32 slot=prefill_ring_slot(group,i,32,16);
  assert(slot<32);
  if(group>=2)assert(slot==prefill_ring_slot(group-2,i,32,16));
  if(group)assert(slot!=prefill_ring_slot(group-1,i,32,16));
 }
 u32 words[8];prefill_share_stamp_words(0x1234000100ULL,words);
 assert(words[0]==0x20018000 && words[1]==0xcab5 && words[2]==0x20038090);
 assert(words[3]==0x12 && words[4]==0x34000100 && words[5]==1);
 assert(words[6]==0x200180c0 && (words[7]&3)==0 && ((words[7]>>3)&3)==2 && (words[7]&4));
 return 0;
}
