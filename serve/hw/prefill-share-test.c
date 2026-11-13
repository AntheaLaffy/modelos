/* SPDX-License-Identifier: MIT */
/* CPU tests of production share policy/ring geometry and CE marker encoding. */
#include <assert.h>
#include <stdint.h>
typedef uint32_t u32;typedef uint64_t u64;
#include "../offload/prefill-share.h"
int main(void) {
 assert(prefill_share_take(47900,159000,100,100)==77);
 assert(prefill_share_take(159000,47900,100,100)==0);
 assert(prefill_share_take(100,100,100,100)==0);
 assert(prefill_share_take(0,0,100,100)==50);
 assert(prefill_share_take(1,999,100,100)==90);
 assert(prefill_share_take(47900,159000,100,12)==12);
 assert(prefill_share_ema(0,100)==100 && prefill_share_ema(100,200)==125);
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
