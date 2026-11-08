/* SPDX-License-Identifier: MIT */
#include <assert.h>
#include "serve/memory/placement.h"
#include "serve/memory/move.h"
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
 b[1].moving=0;
 struct mos_move_item items[2]={{.group=&ga,.key=1,.target=a[1]}, {.group=&gb,.key=1,.target=b[1]}};
 items[0].target.flags=MOS_MEMORY_RAM;items[0].target.gpu_va=0;items[0].target.ram_gpu_va=0x60000;
 items[1].target.flags=MOS_MEMORY_GPU;items[1].target.gpu_va=0x70000;
 struct mos_move_op op={0};
 assert(!mos_group_acquire(&ga,1,&s));
 assert(mos_move_begin(&op,items,2)==-16&&!op.active&&!b[1].moving);
 assert(!mos_group_release(&ga,1,s.epoch));
 assert(!mos_move_begin(&op,items,2)&&a[1].moving&&b[1].moving);
 assert(a[1].gpu_va==0x30000&&b[1].ram_gpu_va==0x40000);
 assert(mos_group_acquire(&ga,1,&s)==-11);
 assert(!mos_move_finish(&op,0)&&!a[1].moving&&!b[1].moving);
 assert(a[1].gpu_va==0&&a[1].ram_gpu_va==0x60000&&a[1].epoch==1);
 assert(b[1].gpu_va==0x70000&&b[1].epoch==1);
 assert(!mos_move_begin(&op,items,2));
 assert(mos_move_finish(&op,-5)==-5&&b[1].gpu_va==0x70000&&b[1].epoch==1);
 items[1]=items[0];
 assert(mos_move_begin(&op,items,2)==-16&&!a[1].moving&&!op.active);
 return 0;
}
