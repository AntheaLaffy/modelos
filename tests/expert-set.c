/* SPDX-License-Identifier: MIT */
/* Actual per-Instance cache +typed restore, explicit host-only completions. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include <stdbool.h>
#include "serve/offload/expert-set.h"
static mos_u64 role_pa(const void *address){return (uintptr_t)address;}
#include "serve/offload/catalog.c"
#include "serve/offload/expert-input.c"
#include "serve/offload/expert-set.c"
#include "os/mem/placement/placement.h"
static unsigned char disk[2*3*16*1024];
static bool reserved,active;
static int disk_error,post_error;
static mos_u64 source,target;
static unsigned reads;
int mos_offload_image_reserve_into(mos_u32 slot,mos_u64 logical,mos_u64 destination,mos_u64 bytes)
{
 assert(slot==7&&bytes==16);if(reserved)return -16;
 assert(logical>>48==MOS_OFFLOAD_SOURCE_PACK);logical-=MOS_OFFLOAD_SOURCE(MOS_OFFLOAD_SOURCE_PACK);
 assert(logical<=sizeof(disk)-bytes);source=logical;target=destination;reserved=true;return 0;
}
int mos_offload_image_post(mos_u32 slot)
{
 assert(slot==7&&reserved&&!active);if(post_error)return post_error;
 active=true;return 0;
}
int mos_offload_image_poll(void)
{
 assert(active);active=reserved=false;reads++;
 if(disk_error)return -5;
 memcpy((void *)(uintptr_t)target,disk+source,16);return 1;
}
static void ready(struct mos_expert_set *s)
{
 for(unsigned n=0;n<80&&s->state!=MOS_EXPERT_SET_READY;n++)assert(!mos_expert_set_poll(s)||s->state==MOS_EXPERT_SET_READY);
 assert(s->state==MOS_EXPERT_SET_READY);
}
static void expected(const void *ram,unsigned model,unsigned expert)
{
 for(unsigned role=0;role<3;role++)assert(!memcmp((const char *)ram+role*16,disk+model*96+role*32+expert*16,16));
}
int main(void)
{
 struct mos_strata_expert_format format={.n_embd=2,.n_ff=2,.gu_row=8,.down_row=8,.up_offset=16,.down_offset=32,.blob_bytes=48};
 struct mos_source_object tensors[2][3]={0};struct mos_expert_layer images[2]={0};
 for(unsigned model=0;model<2;model++){
  images[model].format=&format;images[model].experts=2;
  for(unsigned r=0;r<3;r++){
   struct mos_source_object *o=&tensors[model][r];o->logical=model*96+r*32;o->bytes=32;
   o->shape[0]=o->shape[1]=o->shape[2]=2;o->kind=1;images[model].tensors[r]=o;
  }
 }
 for(unsigned n=0;n<sizeof(disk);n++)disk[n]=n+1;
 struct mos_expert_set a={0},b={0};struct mos_expert_entry ae[4]={0},be[1]={0};
 struct mos_expert_layer alayers[2]={images[0],images[1]},blayer=images[1];
 alayers[0].ram_slots=alayers[1].ram_slots=2;blayer.ram_slots=1;
 unsigned char aram[192],bram[48],cram[48];
 struct mos_object_id aid={123,1,1},bid={123,2,1},cid={123,3,1};
 assert(!mos_expert_set_bind(&a,alayers,2,ae,4,7));assert(!mos_expert_set_bind(&b,&blayer,1,be,1,7));
 struct mos_expert_backing ab[2]={{aid,aram,96,0x200000,0},{{123,9,1},aram+96,96,0x600000,0}};
 struct mos_expert_backing bb={bid,bram,sizeof(bram),0,0};
 assert(!mos_expert_set_backing(&a,ab,2));
 assert(!mos_expert_set_backing(&b,&bb,1));
 struct mos_group_image ashape={.rows=2,.members=2,.stride=48,.variants=~0U};
 struct mos_residency ar[4];for(unsigned i=0;i<4;i++)ar[i]=(struct mos_residency){.flags=MOS_MEMORY_DISK,.slot=-1};
 struct mos_group ag;assert(!mos_group_bind(&ag,&ashape,ar,sizeof(ar),0));a.group=&ag;

 int ids[3]={1,0,1},one=0;assert(!mos_expert_set_post(&a,0,ids,3));ids[0]=99;
 assert(!mos_expert_set_post(&b,0,&one,1));
 for(unsigned n=0;n<160&&(a.state!=MOS_EXPERT_SET_READY||b.state!=MOS_EXPERT_SET_READY);n++){
  if(a.state!=MOS_EXPERT_SET_READY)assert(mos_expert_set_poll(&a)>=0);
  if(b.state!=MOS_EXPERT_SET_READY)assert(mos_expert_set_poll(&b)>=0);
 }
 assert(a.state==MOS_EXPERT_SET_READY&&b.state==MOS_EXPERT_SET_READY&&reads==9);
 const void *ap,*bp;mos_u64 bytes;struct mos_object_id object;
 assert(mos_expert_set_get(&a,0,0,&ap,&bytes,0)==-16);
 assert(!mos_expert_set_acquire(&a)&&!mos_expert_set_acquire(&b));
 assert(!mos_expert_set_get(&a,0,0,&ap,&bytes,&object)&&bytes==48&&object.slot==aid.slot);expected(ap,0,0);
 assert(!mos_expert_set_get(&b,0,0,&bp,&bytes,&object)&&bytes==48&&object.slot==bid.slot);expected(bp,1,0);
 assert(ap!=bp&&mos_expert_set_clear(&a)==-16);
 assert(ae[0].gpu==0x200000&&ae[2].gpu==0x600000&&ae[2].object.slot==9);
 assert(!mos_expert_set_put(&a)&&!mos_expert_set_put(&b));
 int selected[96];for(unsigned n=0;n<96;n++)selected[n]=n%2;
 unsigned before=reads;selected[95]=2;
 assert(mos_expert_set_post(&a,0,selected,96)==-22&&a.state==MOS_EXPERT_SET_READY);
 selected[95]=1;assert(!mos_expert_set_post(&a,0,selected,96));ready(&a);
 assert(a.loads==2&&a.hits==2&&a.allocated_bytes==sizeof(aram)&&reads==before);
 assert(!mos_expert_set_post(&a,1,&one,1));ready(&a);
 int mixed[2]={1,0};assert(!mos_expert_set_post(&a,1,mixed,2));ready(&a);
 assert(a.loads==4&&a.hits==3&&!a.evictions&&a.allocated_bytes==sizeof(aram));
 struct mos_selection bank_view;
 assert(!mos_group_select(&ag,0,~0U,&bank_view)&&bank_view.variant==MOS_SELECT_PCIE&&bank_view.gpu==0x200030);
 assert(!mos_group_select(&ag,1,~0U,&bank_view)&&bank_view.gpu==0x200000);
 assert(!mos_group_select(&ag,2,~0U,&bank_view)&&bank_view.gpu==0x600000);
 assert(!mos_group_select(&ag,3,~0U,&bank_view)&&bank_view.gpu==0x600030);

 assert(!mos_expert_set_acquire(&a));
 assert(!mos_expert_set_get(&a,1,0,&ap,&bytes,0));expected(ap,1,0);
 assert(!mos_expert_set_get(&a,1,1,&ap,&bytes,0));expected(ap,1,1);
 assert(!mos_expert_set_put(&a));
 assert(mos_expert_set_post(&b,0,mixed,2)==-28&&b.state==MOS_EXPERT_SET_READY);
 one=1;assert(!mos_expert_set_post(&b,0,&one,1));ready(&b);assert(b.evictions==1&&b.loads==2);
 assert(!mos_expert_set_acquire(&b));assert(!mos_expert_set_get(&b,0,1,&bp,&bytes,0));expected(bp,1,1);assert(!mos_expert_set_put(&b));
 int rc;do{rc=mos_expert_set_clear(&a);}while(!rc);assert(rc==1&&a.allocated_bytes==sizeof(aram));
 for(unsigned i=0;i<4;i++)assert(ar[i].flags==MOS_MEMORY_DISK&&!ar[i].ram_gpu_va);
 do{rc=mos_expert_set_clear(&b);}while(!rc);assert(rc==1&&b.allocated_bytes==sizeof(bram));
 /* Clear releases logical views only. The Model's one backing Object remains
  * owned until its own fenced retirement, including failed disk restores. */
 struct mos_expert_set c={0};struct mos_expert_entry ce[1]={0};struct mos_expert_layer clayer=images[0];clayer.ram_slots=1;
 assert(!mos_expert_set_bind(&c,&clayer,1,ce,1,7));struct mos_expert_backing cb={cid,cram,sizeof(cram),0,0};assert(!mos_expert_set_backing(&c,&cb,1));
 assert(!mos_expert_set_post(&c,0,&one,1));disk_error=1;
 for(unsigned n=0;n<12&&c.state!=MOS_EXPERT_SET_FAILED;n++)mos_expert_set_poll(&c);
 assert(c.state==MOS_EXPERT_SET_FAILED&&!c.active&&c.allocated_bytes==48&&mos_expert_set_acquire(&c)==-16);
 disk_error=0;do{rc=mos_expert_set_clear(&c);}while(!rc);assert(rc==1&&ce[0].ram==cram);
 /* A bank larger than the old route-sized cache still uses one Object ID. */
 struct mos_source_object wt[3];struct mos_expert_layer wl={.format=&format,.experts=1024,.ram_slots=1024};
 for(unsigned r=0;r<3;r++){wt[r]=tensors[0][r];wt[r].shape[2]=1024;wt[r].bytes=16*1024;wt[r].logical=r*16*1024;wl.tensors[r]=wt+r;}
 static struct mos_expert_entry we[1024];static unsigned char wr[1024*48];struct mos_expert_set w={0};
 assert(!mos_expert_set_bind(&w,&wl,1,we,1024,7));struct mos_expert_backing wb={{123,4,1},wr,sizeof(wr),0,0};assert(!mos_expert_set_backing(&w,&wb,1));
 int far[2]={511,1023};assert(!mos_expert_set_post(&w,0,far,2));ready(&w);assert(!mos_expert_set_acquire(&w));
 for(unsigned n=0;n<2;n++){
  assert(!mos_expert_set_get(&w,0,far[n],&ap,&bytes,&object)&&object.slot==4);
  for(unsigned r=0;r<3;r++)assert(!memcmp((const char *)ap+r*16,disk+r*16*1024+far[n]*16,16));
 }
 assert(mos_expert_set_get(&w,1,0,&ap,&bytes,0)==-22);
 assert(!mos_expert_set_put(&w));
 /* A layer spans multiple noncontiguous banks and another shares a bank.
  * Exactly sized views preserve GPU aliases; undersized banks change nothing. */
 struct mos_expert_set split={0};struct mos_expert_entry se[4]={0};
 assert(!mos_expert_set_bind(&split,alayers,2,se,4,7));
 unsigned char fragments[3][96];
 struct mos_expert_backing sb[3]={{{123,10,1},fragments[0],64,0x800000,1024},
  {{123,11,1},fragments[1],96,0xa00000,2048},{{123,12,1},fragments[2],48,0xc00000,4096}};
 assert(mos_expert_set_backing(&split,sb,2)==-28&&split.capacity==4&&!se[0].ram);
 assert(!mos_expert_set_backing(&split,sb,3));
 assert(se[0].layer==0&&se[0].gpu==0x800000&&se[0].object.slot==10);
 assert(se[1].layer==0&&se[1].gpu==0xa00000&&se[1].object.slot==11);
 assert(se[2].layer==1&&se[2].gpu==0xa00030&&se[2].object.slot==11&&se[2].offset==2096);
 assert(se[3].layer==1&&se[3].gpu==0xc00000&&se[3].object.slot==12);
 /* A fenced CE download can rotate a same-format spare without touching
  * payload bytes or changing ownership of either parent allocation. */
 unsigned char spare_ram[48];memset(spare_ram,0x6d,sizeof(spare_ram));
 struct mos_expert_backing spare={{123,99,1},spare_ram,sizeof(spare_ram),0xe00000,8192};
 struct mos_expert_backing original={se[0].object,se[0].ram,se[0].bytes,se[0].gpu,se[0].offset};
 memset(se[0].ram,0x37,se[0].bytes);split.borrowed=1;
 assert(mos_expert_set_exchange(&split,0,1,&spare)==-16&&spare.object.slot==99);
 split.borrowed=0;spare.bytes--;
 assert(mos_expert_set_exchange(&split,0,1,&spare)==-22&&se[0].object.slot==10);
 spare.bytes++;assert(!mos_expert_set_exchange(&split,0,1,&spare));
 assert(se[0].object.slot==99&&se[0].ram==spare_ram&&se[0].gpu==0xe00000&&se[0].expert==1&&se[0].offset==8192);
 assert(spare.object.slot==original.object.slot&&spare.ram==original.ram&&spare.gpu==original.gpu&&spare.offset==original.offset);
 for(unsigned n=0;n<48;n++){assert(spare_ram[n]==0x6d);assert(((unsigned char *)spare.ram)[n]==0x37);}
 /* A GPU-only layer needs no RAM views, and still joins empty CPU borrows. */
 struct mos_expert_layer gl=images[0];gl.ram_slots=0;struct mos_expert_entry ge[2]={0};struct mos_expert_set g={0};
 assert(!mos_expert_set_bind(&g,&gl,1,ge,2,7));
 struct mos_expert_backing gb={0};assert(!mos_expert_set_backing(&g,&gb,1));
 assert(!g.capacity&&!mos_expert_set_post(&g,0,0,0));assert(mos_expert_set_poll(&g)==1);
 assert(!mos_expert_set_acquire(&g)&&!mos_expert_set_put(&g)&&mos_expert_set_clear(&g)==1);
 /* The device alias describes only fenced, loaded cache contents.
  * A whole-graph reader prevents the same physical view being recycled. */
 struct mos_expert_set placed={0};struct mos_expert_entry pe[1]={0};unsigned char pram[48];
 struct mos_group_image shape={.rows=1,.members=2,.stride=48,.variants=~0U};
 struct mos_residency members[2]={{.flags=MOS_MEMORY_DISK,.slot=-1},{.flags=MOS_MEMORY_DISK,.slot=-1}};
 struct mos_group group;assert(!mos_group_bind(&group,&shape,members,sizeof(members),0));
 assert(!mos_expert_set_bind(&placed,&clayer,1,pe,1,7));
 struct mos_expert_backing pb={cid,pram,sizeof(pram),0x200000,4096};
 assert(!mos_expert_set_backing(&placed,&pb,1));
 placed.group=&group;
 int zero=0;assert(!mos_expert_set_post(&placed,0,&zero,1));ready(&placed);
 assert(members[0].ram_allocation==cid.slot&&members[0].ram_offset==4096);
 struct mos_selection location;assert(!mos_group_acquire(&group,0,&location));
 assert(location.variant==MOS_SELECT_PCIE&&location.gpu==0x200000&&location.cpu==(uintptr_t)pram);
 one=1;assert(mos_expert_set_post(&placed,0,&one,1)==-16);
 assert(pe[0].expert==0&&(members[0].flags&MOS_MEMORY_RAM)&&!placed.evictions);
 assert(mos_expert_set_clear(&placed)==-16);
 assert(!mos_group_release(&group,0,location.epoch));
 assert(!mos_expert_set_post(&placed,0,&one,1));
 assert(members[0].flags==MOS_MEMORY_DISK&&!members[0].cpu&&!members[0].ram_gpu_va);
 ready(&placed);assert(!mos_group_select(&group,1,~0U,&location));
 assert(location.variant==MOS_SELECT_PCIE&&location.gpu==0x200000&&placed.evictions==1);
 assert(members[1].ram_allocation==cid.slot&&members[1].ram_offset==4096);
 before=reads;assert(!mos_expert_set_post(&placed,0,&one,1));ready(&placed);assert(reads==before);
 do{rc=mos_expert_set_clear(&placed);}while(!rc);assert(rc==1&&members[1].flags==MOS_MEMORY_DISK);
 assert(!mos_expert_set_post(&c,0,&one,1));post_error=-22;
 for(unsigned n=0;n<12&&c.state!=MOS_EXPERT_SET_QUARANTINED;n++)mos_expert_set_poll(&c);
 assert(c.state==MOS_EXPERT_SET_QUARANTINED&&reserved&&mos_expert_set_clear(&c)==-16&&ce[0].ram==cram);
 return 0;
}
