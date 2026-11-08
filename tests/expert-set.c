/* SPDX-License-Identifier: MIT */
/* Actual per-Instance cache +typed restore, explicit host-only completions. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include <stdbool.h>
#include "serve/offload/expert-set.h"
static void *role_va(mos_u64 address){return (void *)(uintptr_t)address;}
#include "serve/offload/catalog.c"
#include "serve/offload/expert-input.c"
#include "serve/offload/expert-set.c"
static struct {void *ram;mos_u64 bytes;} objects[16];
static unsigned last,live,free_calls,free_error,location_error,allocation_error;
static unsigned char disk[192],scratch[16];
static bool reserved,resident,active;
static int disk_error,post_error;
static mos_u64 source;
static unsigned reads;
static int (*continuation)(void *,mos_u32);
static void *context;
int mos_role_ram_alloc(u32 kind,u64 bytes,u64 alignment,struct mos_object_id *out)
{
 assert(kind==2&&bytes==48&&alignment==64&&last<16);
 if(allocation_error)return -12;
 unsigned n=last++;objects[n].ram=aligned_alloc(64,64);assert(objects[n].ram);
 objects[n].bytes=bytes;memset(objects[n].ram,0xcc,64);
 *out=(struct mos_object_id){123,n+1,1};live++;return 0;
}
int mos_role_object_location(struct mos_object_id id,u64 *physical,u64 *bytes,u32 *tier)
{
 assert(id.namespace==123&&id.generation==1&&id.slot&&objects[id.slot-1].ram);
 if(location_error)return -5;
 *physical=(uintptr_t)objects[id.slot-1].ram;*bytes=objects[id.slot-1].bytes;*tier=0;return 0;
}
int mos_role_object_free(struct mos_object_id id)
{
 assert(id.namespace==123&&id.generation==1&&id.slot&&objects[id.slot-1].ram);free_calls++;
 if(free_error==id.slot)return -16;
 free(objects[id.slot-1].ram);objects[id.slot-1].ram=0;live--;return 0;
}
int mos_offload_image_reserve_typed(mos_u32 slot,mos_u64 logical,mos_u64 destination,mos_u64 bytes,mos_u32 kind)
{
 assert(slot==7&&!destination&&bytes==16&&kind==2);
 if(reserved)return -16;
 assert(logical<=sizeof(disk)-bytes);source=logical;reserved=true;return 0;
}
int mos_offload_image_target(mos_u32 slot,mos_u64 *address,mos_u64 *bytes)
{assert(slot==7&&reserved);*address=(uintptr_t)scratch;*bytes=16;return 0;}
int mos_offload_image_post_cpu(mos_u32 slot,int (*run)(void *,mos_u32),void *opaque)
{
 assert(slot==7&&reserved&&!active);if(post_error)return post_error;
 continuation=run;context=opaque;active=true;return 0;
}
int mos_offload_image_poll(void)
{
 assert(active);active=false;reads++;
 if(disk_error){reserved=false;return -5;}
 memcpy(scratch,disk+source,16);assert(!continuation(context,0));resident=true;return 1;
}
int mos_offload_image_release(mos_u32 slot)
{assert(slot==7&&resident&&reserved&&!active);resident=reserved=false;return 0;}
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
 struct mos_expert_set a={0},b={0};struct mos_expert_entry ae[2]={0},be[1]={0};
 struct mos_expert_layer alayers[2]={images[0],images[1]};
 assert(!mos_expert_set_bind(&a,alayers,2,ae,2,7));assert(!mos_expert_set_bind(&b,images+1,1,be,1,7));
 assert(mos_expert_set_bind(&a,images,1,ae,2,7)==-16);
 int ids[3]={1,0,1},one=0;assert(!mos_expert_set_post(&a,0,ids,3));ids[0]=99;
 assert(!mos_expert_set_post(&b,0,&one,1));
 /* Two Instances interleave through one scratch/CPU port; neither consumes
  * the other's completion or aliases its same-numbered expert object. */
 for(unsigned n=0;n<160&&(a.state!=MOS_EXPERT_SET_READY||b.state!=MOS_EXPERT_SET_READY);n++){
  if(a.state!=MOS_EXPERT_SET_READY)assert(mos_expert_set_poll(&a)>=0);
  if(b.state!=MOS_EXPERT_SET_READY)assert(mos_expert_set_poll(&b)>=0);
 }
 assert(a.state==MOS_EXPERT_SET_READY&&b.state==MOS_EXPERT_SET_READY&&live==3&&reads==9);
 const void *ap,*bp;mos_u64 bytes;struct mos_object_id aid,bid;
 assert(mos_expert_set_get(&a,0,0,&ap,&bytes,0)==-16);
 assert(!mos_expert_set_acquire(&a)&&!mos_expert_set_acquire(&b));
 assert(!mos_expert_set_get(&a,0,0,&ap,&bytes,&aid)&&bytes==48);expected(ap,0,0);
 assert(!mos_expert_set_get(&b,0,0,&bp,&bytes,&bid)&&bytes==48);expected(bp,1,0);
 assert(ap!=bp&&aid.slot!=bid.slot);
 assert(mos_expert_set_get(&a,1,0,&ap,&bytes,0)==-61);
 assert(mos_expert_set_clear(&a)==-16&&mos_expert_set_post(&a,0,&one,1)==-16&&!free_calls);
 assert(!mos_expert_set_put(&a)&&!mos_expert_set_put(&b));assert(mos_expert_set_put(&a)==-116);
 /* Routing multiplicity is independent of admitted distinct-expert storage.
  * A late invalid ID must leave the previous ready plan and owners intact. */
 int selected[96];for(unsigned n=0;n<96;n++)selected[n]=n%2;
 unsigned before=reads;selected[95]=2;
 assert(mos_expert_set_post(&a,0,selected,96)==-22&&a.state==MOS_EXPERT_SET_READY&&live==3);
 selected[95]=1;assert(!mos_expert_set_post(&a,0,selected,96));
 memset(selected,0xff,sizeof(selected));ready(&a);
 assert(a.loads==2&&a.hits==2&&a.source_bytes==96&&a.allocated_bytes==96&&reads==before);
 /* Retain the previous Step, replace cold entries on demand, and protect
  * a cache hit appearing after a miss in the same incoming route. */
 one=0;assert(!mos_expert_set_post(&a,1,&one,1));ready(&a);
 int mixed[2]={1,0};assert(!mos_expert_set_post(&a,1,mixed,2));ready(&a);
 assert(a.loads==4&&a.hits==3&&a.evictions==2&&a.allocated_bytes==96&&live==3);
 assert(!mos_expert_set_acquire(&a));
 assert(!mos_expert_set_get(&a,1,0,&ap,&bytes,0));expected(ap,1,0);
 assert(!mos_expert_set_get(&a,1,1,&ap,&bytes,0));expected(ap,1,1);
 assert(!mos_expert_set_put(&a));
 int too_many[2]={0,1};assert(mos_expert_set_post(&b,0,too_many,2)==-28&&b.state==MOS_EXPERT_SET_READY&&live==3);
 one=1;assert(!mos_expert_set_post(&b,0,&one,1));ready(&b);
 assert(b.evictions==1&&b.loads==2&&live==3);
 assert(!mos_expert_set_acquire(&b));assert(!mos_expert_set_get(&b,0,1,&bp,&bytes,0));expected(bp,1,1);assert(!mos_expert_set_put(&b));
 free_error=ae[0].object.slot;assert(mos_expert_set_clear(&a)==-16&&ae[0].object.slot==free_error&&a.allocated_bytes==96);
 free_error=0;int rc;do{rc=mos_expert_set_clear(&a);}while(!rc);assert(rc==1&&!a.allocated_bytes);
 do{rc=mos_expert_set_clear(&b);}while(!rc);assert(rc==1&&!live);
 /* Allocation metadata survives a location failure and can retire exactly. */
 struct mos_expert_set c={0};struct mos_expert_entry ce[1]={0};one=0;
 assert(!mos_expert_set_bind(&c,images,1,ce,1,7));assert(!mos_expert_set_post(&c,0,&one,1));allocation_error=1;
 unsigned frees=free_calls;assert(mos_expert_set_poll(&c)==-12&&!live&&!c.allocated_bytes);
 do{rc=mos_expert_set_clear(&c);}while(!rc);assert(rc==1&&free_calls==frees);
 allocation_error=0;assert(!mos_expert_set_post(&c,0,&one,1));location_error=1;
 assert(mos_expert_set_poll(&c)==-5&&ce[0].state==MOS_EXPERT_ENTRY_OWNED&&c.allocated_bytes==48&&live==1);
 location_error=0;do{rc=mos_expert_set_clear(&c);}while(!rc);assert(rc==1&&!live&&!c.allocated_bytes);
 assert(!mos_expert_set_post(&c,0,&one,1));disk_error=1;
 for(unsigned n=0;n<12&&c.state!=MOS_EXPERT_SET_FAILED;n++)mos_expert_set_poll(&c);
 assert(c.state==MOS_EXPERT_SET_FAILED&&!c.active&&live==1&&mos_expert_set_acquire(&c)==-16);
 disk_error=0;do{rc=mos_expert_set_clear(&c);}while(!rc);assert(rc==1&&!live);
 assert(!mos_expert_set_post(&c,0,&one,1));post_error=-22;
 for(unsigned n=0;n<12&&c.state!=MOS_EXPERT_SET_QUARANTINED;n++)mos_expert_set_poll(&c);
 assert(c.state==MOS_EXPERT_SET_QUARANTINED&&live==1&&reserved&&mos_expert_set_clear(&c)==-16);
 return 0;
}
