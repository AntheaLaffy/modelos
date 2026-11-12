/* SPDX-License-Identifier: MIT */
/* Host routing/index protocol only; no GPU arithmetic qualification. */
#include <assert.h>
#include "serve/offload/prefill-resident.h"
int main(void)
{
 struct mos_residency table[512]={0};u32 order[512],scratch[512];
 for(u32 count=0;count<=512;count++) {
  u32 expected=0;
  for(u32 i=0;i<count;i++) {
   order[i]=i;
   table[i]=(struct mos_residency){.flags=i%3?MOS_MEMORY_RAM:MOS_MEMORY_GPU,.gpu_va=0x10000+4096*i,.slot=(int)i};
   if(i%3==0)expected++;
  }
  u32 resident=mos_prefill_resident_first(table,order,scratch,count);
  assert(resident==expected);
  for(u32 i=0,hot=0,cold=resident;i<count;i++) {
   if(i%3==0)assert(order[hot++]==i);
   else assert(order[cold++]==i);
  }
 }
 /* Rebuild the same grouping map the walk uses; every original routing
  * entry must resolve to its own expert and token after reordering. */
 const u32 ids[]={4,1,2,4,0,2,5,1,4,0};
 u32 counts[6]={0},offset[6],fill[6],slot[10],src[10];
 for(u32 i=0;i<6;i++){order[i]=i;table[i].flags=MOS_MEMORY_RAM;}
 table[2].flags=table[4].flags=MOS_MEMORY_GPU;
 assert(mos_prefill_resident_first(table,order,scratch,6)==2);
 for(u32 i=0;i<10;i++)counts[ids[i]]++;
 for(u32 i=0,row=0;i<6;i++){offset[order[i]]=fill[order[i]]=row;row+=counts[order[i]];}
 for(u32 i=0;i<10;i++){slot[i]=fill[ids[i]]++;src[slot[i]]=i/2;}
 for(u32 i=0;i<10;i++) {
  assert(slot[i]>=offset[ids[i]]&&slot[i]<offset[ids[i]]+counts[ids[i]]);
  assert(src[slot[i]]==i/2);
  for(u32 j=0;j<i;j++)assert(slot[j]!=slot[i]);
 }
 assert(!mos_prefill_group_streamed(32,0,16));
 assert(!mos_prefill_group_streamed(32,16,16));
 assert(mos_prefill_group_streamed(32,32,16));
 assert(mos_prefill_group_streamed(20,16,16));
 assert(mos_prefill_group_streamed(0,0,16));
 return 0;
}
