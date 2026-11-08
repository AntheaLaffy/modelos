/* SPDX-License-Identifier: MIT */
#include <assert.h>
#include "serve/memory/placement.h"
int main(void)
{
 const struct mos_group_image routed={.name="routed",.rows=2,.members=3,.stride=4096,.variants=~0U};
 const struct mos_group_image blocks={.name="blocks",.rows=1,.members=2,.stride=8192,.variants=~0U};
 struct mos_residency a[6]={0},b[2]={0};struct mos_group ga,gb;
 assert(!mos_group_bind(&ga,&routed,a,sizeof(a),0x10000));
 assert(!mos_group_bind(&gb,&blocks,b,sizeof(b),0x20000));
 a[1]=(struct mos_residency){.flags=MOS_MEMORY_GPU,.gpu_va=0x30000,.slot=4};
 b[1]=(struct mos_residency){.flags=MOS_MEMORY_RAM,.ram_gpu_va=0x40000,.cpu=0x50000,.slot=-1};
 struct mos_selection s;
 assert(!mos_group_acquire(&ga,1,&s)&&s.variant==MOS_SELECT_GPU&&s.gpu==0x30000&&s.bytes==4096);
 assert(a[1].readers==1&&!b[1].readers);
 assert(mos_group_release(&ga,1,s.epoch+1)==-116&&a[1].readers==1);
 assert(!mos_group_release(&ga,1,s.epoch)&&!a[1].readers);
 assert(!mos_group_select(&gb,1,~0U,&s)&&s.variant==MOS_SELECT_PCIE&&s.gpu==0x40000&&s.bytes==8192);
 b[1].preferred=MOS_SELECT_CPU;
 assert(!mos_group_select(&gb,1,~0U,&s)&&s.variant==MOS_SELECT_CPU&&s.cpu==0x50000);
 b[1].moving=1;
 assert(mos_group_acquire(&gb,1,&s)==-11&&!b[1].readers);
 assert(!mos_group_select(&ga,0,~0U,&s)&&s.variant==MOS_SELECT_WAIT);
 assert(mos_group_select(&ga,ga.count,~0U,&s)==-22);
 assert(mos_group_bind(&ga,&routed,a,sizeof(a)-1,0)==-28);
 return 0;
}
