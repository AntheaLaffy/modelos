/* SPDX-License-Identifier: MIT */
/* Host descriptor protocol check; no GPU arithmetic is qualified. */
#include <assert.h>
#include <string.h>
#include "serve/offload/prefill-cache.h"
int main(void)
{
 const u32 original[8]={0x20012000,0xcec0,0x20012000|(0x21c/4),0x1011,
  0x20012000|(0x2b4/4),0x42000030,0x20012000|(0x2c0/4),9};
 u32 push[8],qmd[96],before[96];
 for(u32 i=0;i<96;i++)before[i]=0x40000000U+i;
 before[14]|=(1U<<28)|(1U<<29);
 /* A fresh upload or context borrow must still invalidate all caches. */
 memcpy(push,original,sizeof(push));memcpy(qmd,before,sizeof(qmd));
 mos_prefill_cached_root(push,qmd,0);
 assert(!memcmp(push,original,sizeof(push))&&!memcmp(qmd,before,sizeof(qmd)));
 /* For later roots retain shader-data refresh, QMD address, PCAS action,
  * dependencies and release barriers; only immutable caches stay warm. */
 for(u32 root=1;root<=33;root++) {
  memcpy(push,original,sizeof(push));memcpy(qmd,before,sizeof(qmd));
  mos_prefill_cached_root(push,qmd,root);
  assert(push[2]==(0x20012000|(0x1698/4))&&push[3]==0x10);
  assert(!memcmp(push,original,2*sizeof(u32)));
  assert(!memcmp(push+4,original+4,4*sizeof(u32)));
  for(u32 i=0;i<96;i++) {
   if(i==14)assert(qmd[i]==(before[i]&~((1U<<28)|(1U<<29))));
   else assert(qmd[i]==before[i]);
  }
 }
 return 0;
}
