/* SPDX-License-Identifier: MIT */
/* Actual Instance placement snapshot; no GPU execution or fake DMA fence. */
#include <assert.h>
#include <string.h>
#include "serve/offload/residency.h"
static struct mos_strata_expert_format formats[2];
static mos_u32 pcie[2];
static const struct mos_strata_residency initial[4]={
 {.flags=MOS_STRATA_RAM,.slot=-1},{.flags=MOS_STRATA_RAM,.slot=-1},
 {.flags=MOS_STRATA_RAM,.slot=-1},{.flags=MOS_STRATA_RAM,.slot=-1}};
static unsigned reads;static char backing[16];
static int ram(void *p,mos_u64 key,mos_u32 bank,mos_u64 at,mos_u64 bytes,const void **out)
{(void)p;assert(key==2&&bank==901&&at==4096&&bytes==sizeof(backing));reads++;*out=backing;return 0;}
static void poison(const int *slots)
{for(unsigned n=0;n<4;n++)assert(slots[n]==(int)0xa5a5a5a5U);}
int main(void)
{
 struct mos_strata_tier_image image={2,2,formats,pcie,initial};
 struct mos_strata_tier_instance a={0},b={0};struct mos_strata_residency ar[4],br[4];int as[4],bs[4];
 assert(!mos_strata_tier_bind(&a,&image,ar,sizeof(ar),0,ram));
 assert(!mos_strata_tier_bind(&b,&image,br,sizeof(br),0,ram));
 assert(!mos_strata_tier_slots(&a,as,sizeof(as)));
 for(unsigned n=0;n<4;n++)assert(as[n]==-1);
 ar[2]=(struct mos_strata_residency){.flags=MOS_STRATA_RAM|MOS_STRATA_GPU,.slot=7,.gpu_va=0x4200000000ULL};
 assert(!mos_strata_tier_slots(&a,as,sizeof(as))&&as[0]==-1&&as[2]==7);
 br[2]=(struct mos_strata_residency){.flags=MOS_STRATA_GPU,.slot=19,.gpu_va=0x4201000000ULL};
 assert(!mos_strata_tier_slots(&b,bs,sizeof(bs))&&bs[2]==19&&as[2]==7);
 ar[2]=initial[2];assert(!mos_strata_tier_slots(&a,as,sizeof(as))&&as[2]==-1&&bs[2]==19);
 for(unsigned scenario=0;scenario<6;scenario++) {
  memcpy(ar,initial,sizeof(ar));memset(as,0xa5,sizeof(as));mos_u64 capacity=sizeof(as);int expected=-22;
  if(scenario==0){ar[3].flags=0;expected=-61;}
  if(scenario==1)ar[3].slot=5;
  if(scenario==2){ar[3].flags=MOS_STRATA_GPU;ar[3].slot=5;}
  if(scenario==3){ar[3].flags=MOS_STRATA_GPU;ar[3].gpu_va=0x4200000000ULL;}
  if(scenario==4){ar[3].flags=8;expected=-61;}
  if(scenario==5){capacity--;expected=-28;}
  assert(mos_strata_tier_slots(&a,as,capacity)==expected);poison(as);
 }
 memcpy(ar,initial,sizeof(ar));struct mos_strata_residency saved[4];memcpy(saved,ar,sizeof(ar));
 assert(mos_strata_tier_slots(&a,(int *)ar,sizeof(ar))==-22&&!memcmp(ar,saved,sizeof(ar)));
 /* Logical member2 survives a Move into Object901 at a nonzero offset. */
 formats[1].blob_bytes=sizeof(backing);
 ar[2]=(struct mos_strata_residency){.flags=MOS_MEMORY_RAM,.slot=-1,
  .ram_allocation=901,.ram_offset=4096,.bytes=sizeof(backing),.cpu=(mos_u64)(unsigned long)backing};
 struct mos_strata_expert_view view;
 assert(!mos_strata_tier_expert(&a,1,0,&view)&&view.ram==backing&&reads==1);
 mos_strata_tier_unbind(&a);assert(mos_strata_tier_slots(&a,as,sizeof(as))==-22);
 return 0;
}
