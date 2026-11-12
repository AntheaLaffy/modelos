/* SPDX-License-Identifier: MIT */
/* Host protocol check: no GPU execution or arithmetic qualification. */
#include <assert.h>
#include <string.h>
#include "serve/offload/prefill-ring.h"
int main(void)
{
 struct mos_prefill_ring ring={0};u32 qmd[32][96]={{0}};
 const u64 address=0x1234560040ULL;
 assert(mos_prefill_ring_mark(&ring,0)==-22&&!ring.count);
 for(u32 group=0;group<32;group++) {
  /* A descriptor chain cleared release0 but retains its dependency and
   * memory barriers. Arming must not alter those or the next QMD address. */
  qmd[group][9]=0x100;qmd[group][10]=0x7f00;
  qmd[group][12]=0x123400+group;qmd[group][19]=0x30000;
  assert(!mos_prefill_ring_mark(&ring,qmd[group]));
 }
 assert(mos_prefill_ring_mark(&ring,qmd[0])==-28&&ring.count==32);
 assert(mos_prefill_ring_arm(&ring,0)==-22);
 assert(mos_prefill_ring_arm(&ring,address+1)==-22);
 assert(mos_prefill_ring_arm(&ring,1ULL<<40)==-22);
 assert(!mos_prefill_ring_arm(&ring,address));
 for(u32 group=0;group<32;group++) {
  assert(qmd[group][9]==0x101&&qmd[group][10]==0x7f00);
  assert(qmd[group][12]==0x123400+group&&qmd[group][19]==0x30000);
  assert(((u64)qmd[group][16]<<32|qmd[group][15])==address);
  assert(qmd[group][17]==group+1);
 }
 /* Exercise a copy engine running ahead of the compute stream. A half may
  * be overwritten after its old gather, while that group's products still
  * run on separate buffers. The old graph tail remains outstanding. */
 u32 payload=0,half[2]={0},copies=0,gathered=0,products=0;
 while(products<32) {
  while(copies<32&&payload>=mos_prefill_ring_wait(copies)) {
   if(copies>=2)assert(gathered>=copies-1);
   half[copies%2]=copies+1;copies++;
  }
  assert(copies>gathered&&half[gathered%2]==gathered+1);
  payload=qmd[gathered][17];gathered++;
  /* This overwrite must be possible BEFORE the just-gathered group's
   * products retire, and must not damage the next group's staging half. */
  if(copies<32&&payload>=mos_prefill_ring_wait(copies)) {
   assert(products<gathered&&copies==gathered+1);
   half[copies%2]=copies+1;copies++;
  }
  products++;
 }
 assert(copies==32&&gathered==32&&payload==32);
 return 0;
}
