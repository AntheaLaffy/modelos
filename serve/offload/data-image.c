/* SPDX-License-Identifier: MIT */
#include "data-image.h"
extern void *mos_owner_ram_address(struct mos_object_id,mos_u64);
static int data_image_error(struct mos_data_image *i,int rc,int unknown) {
 i->error=rc;i->phase=unknown?MOS_DATA_IMAGE_UNCERTAIN:MOS_DATA_IMAGE_FAILED;return rc;
}
__attribute__((used,retain,visibility("default")))
int mos_data_image_start(struct mos_data_image *i,const struct mos_data_source *s,
 const void *raw,mos_u64 raw_bytes,mos_u32 slot,struct mos_program_resident *banks,
 mos_u32 capacity,struct mos_program_mapping *maps,mos_u32 map_capacity) {
 if(!i||i->phase||i->pins||!s||!s->banks||!s->spans||!s->aliases||!s->count||!s->parts||!s->maps||
    !banks||!maps||capacity<s->count||map_capacity<s->maps||slot>=MOS_OFFLOAD_IMAGE_SLOTS||raw_bytes!=s->raw_bytes||
    (raw_bytes&&(!raw||raw_bytes>~(unsigned long)0-(unsigned long)raw)))return -22;
 mos_u32 part=0,map=0;mos_u64 total=0;
 for(mos_u32 n=0;n<s->count;n++) {
  const struct mos_data_bank *b=&s->banks[n];mos_u64 end=0;
  if(banks[n].allocated||!b->bytes||(b->bytes&4095)||b->first!=part||!b->count||b->count>s->parts-part||
     b->alias!=map||!b->aliases||b->aliases>s->maps-map)return -22;
  for(mos_u32 j=part;j<part+b->count;j++) {
   const struct mos_data_span *p=&s->spans[j];
   if(p->reserved||!p->bytes||p->offset<end||p->offset>b->bytes||p->bytes>b->bytes-p->offset||p->kind>MOS_DATA_PACK)return -22;
   mos_u64 limit=p->kind==MOS_DATA_RAW?raw_bytes:s->pack_bytes;
   if(p->kind==MOS_DATA_ZERO){if(p->source)return -22;}
   else if(p->source>limit||p->bytes>limit-p->source)return -22;
   if(p->bytes>~(mos_u64)0-total)return -22;total+=p->bytes;end=p->offset+p->bytes;
  }
  for(mos_u32 j=map;j<map+b->aliases;j++) {
   const struct mos_program_alias *a=&s->aliases[j];
   if(maps[j].lease||maps[j].ticket||a->bank!=n||a->reserved||!a->va||(a->va&4095)||a->va>=(1ULL<<47)||b->bytes>(1ULL<<47)-a->va)return -22;
   for(mos_u32 k=0;k<j;k++)if(a->va<s->aliases[k].va+s->banks[s->aliases[k].bank].bytes&&s->aliases[k].va<a->va+b->bytes)return -22;
  }
  part+=b->count;map+=b->aliases;
 }
 if(part!=s->parts||map!=s->maps||total!=s->initialized_bytes)return -22;
 *i=(struct mos_data_image){.source=s,.raw=raw,.banks=banks,.maps=maps,.slot=slot,.phase=MOS_DATA_IMAGE_ALLOCATE};return 0;
}
__attribute__((used,retain,visibility("default")))
int mos_data_image_poll(struct mos_data_image *i) {
 if(!i||!i->source)return -22;const struct mos_data_source *s=i->source;int rc;
 switch(i->phase) {
 case MOS_DATA_IMAGE_ALLOCATE: {
  if(i->bank==s->count){i->phase=MOS_DATA_IMAGE_READY;return 1;}
  const struct mos_data_bank *b=&s->banks[i->bank];
  /* Let the existing PTE writer select2MiB leaves for an eligible whole
   * object. Request matching physical alignment for EVERY original alias;
   * unaligned views still use4KiB. Do not enlarge the object or VA extent. */
  mos_u64 alignment=(b->bytes&((2ULL<<20)-1))?4096:2ULL<<20;
  for(mos_u32 j=b->alias;j<b->alias+b->aliases;j++)
   if(s->aliases[j].va&((2ULL<<20)-1))alignment=4096;
  rc=mos_role_ram_alloc(0,b->bytes,alignment,&i->banks[i->bank].object);if(rc)return data_image_error(i,rc,0);
  i->banks[i->bank].allocated=1;void *target=mos_owner_ram_address(i->banks[i->bank].object,b->bytes);
  if(!target)return data_image_error(i,-22,0);
  rc=mos_data_input_start(&i->input,s->spans+b->first,b->count,target,b->bytes,i->raw,s->raw_bytes,s->pack_bytes,i->slot);
  if(rc)return data_image_error(i,rc,0);i->phase=MOS_DATA_IMAGE_INPUT;return 0;
 }
 case MOS_DATA_IMAGE_INPUT:
  rc=mos_data_input_poll(&i->input);if(!rc)return 0;
  if(rc<0)return data_image_error(i,rc,i->input.phase==MOS_DATA_UNCERTAIN);
  i->initialized_bytes+=i->input.initialized_bytes;i->cpu_ops+=i->input.cpu_ops;i->move_ops+=i->input.move_ops;
  rc=mos_data_input_retire(&i->input);if(rc)return data_image_error(i,rc,1);
  i->map=s->banks[i->bank].alias;i->phase=MOS_DATA_IMAGE_LEASE;return 0;
 case MOS_DATA_IMAGE_LEASE:
  if(i->map==s->banks[i->bank].alias+s->banks[i->bank].aliases){i->bank++;i->phase=MOS_DATA_IMAGE_ALLOCATE;return 0;}
  rc=mos_role_gpu_va_acquire_at(s->aliases[i->map].va,s->banks[i->bank].bytes,&i->maps[i->map].lease);
  if(rc)return data_image_error(i,rc,rc==-5||rc==-117);i->phase=MOS_DATA_IMAGE_MAP;return 0;
 case MOS_DATA_IMAGE_MAP:
  rc=mos_role_gpu_map(i->banks[i->bank].object,s->aliases[i->map].va,&i->maps[i->map].ticket);
  if(rc)return data_image_error(i,rc,rc==-5||rc==-117);i->phase=MOS_DATA_IMAGE_MAPPING;return 0;
 case MOS_DATA_IMAGE_MAPPING:
  rc=mos_role_gpu_poll(i->maps[i->map].ticket);if(!rc)return 0;
  if(rc<0)return data_image_error(i,rc,1);i->map++;i->phase=MOS_DATA_IMAGE_LEASE;return 0;
 case MOS_DATA_IMAGE_READY:return 1;
 case MOS_DATA_IMAGE_FAILED:case MOS_DATA_IMAGE_UNCERTAIN:return i->error;
 default:return -16;
 }
}
__attribute__((used,retain,visibility("default")))
int mos_data_image_region(const struct mos_data_image *i,mos_u64 va,mos_u64 bytes,
 struct mos_data_view *view) {
 if(!i||!view||!va||!bytes||va>=1ULL<<47||bytes>(1ULL<<47)-va)return -22;
 if(i->phase!=MOS_DATA_IMAGE_READY||!i->source)return -16;
 const struct mos_data_source *s=i->source;
 for(mos_u32 n=0;n<s->maps;n++) {
  const struct mos_program_alias *a=&s->aliases[n];
  if(va<a->va||va-a->va>=s->banks[a->bank].bytes)continue;
  mos_u64 offset=va-a->va,capacity=s->banks[a->bank].bytes;
  if(bytes>capacity-offset)return -22;
  if(!i->banks[a->bank].allocated||!i->maps[n].lease||!i->maps[n].ticket)return -16;
  struct mos_object_id object=i->banks[a->bank].object;
  mos_u64 physical,owned;mos_u32 tier;
  int rc=mos_role_object_location(object,&physical,&owned,&tier);if(rc)return rc;
  if(owned<capacity||tier>1)return -22;
  *view=(struct mos_data_view){.object=object,.cpu=NULL,
   .offset=offset,.bytes=bytes,.va=va,.bank=a->bank};return 0;
 }
 return -2;
}
__attribute__((used,retain,visibility("default")))
int mos_data_image_view(const struct mos_data_image *i,mos_u64 va,mos_u64 bytes,
 struct mos_data_view *view) {
 if(!view)return -22;
 struct mos_data_view region;
 int rc=mos_data_image_region(i,va,bytes,&region);if(rc)return rc;
 mos_u64 capacity=i->source->banks[region.bank].bytes;
 unsigned long base=(unsigned long)mos_owner_ram_address(region.object,capacity);
 if(!base||capacity>~0UL-base)return -22;
 region.cpu=(void *)(base+region.offset);*view=region;return 0;
}
__attribute__((used,retain,visibility("default")))
int mos_data_image_pin(struct mos_data_image *i,struct mos_data_pin *pin) {
 if(!i||!pin)return -22;
 if(pin->image||pin->next||i->phase!=MOS_DATA_IMAGE_READY||!i->source)return -16;
 *pin=(struct mos_data_pin){i,i->pins};i->pins=pin;return 0;
}
__attribute__((used,retain,visibility("default")))
int mos_data_image_unpin(struct mos_data_pin *pin) {
 if(!pin||!pin->image)return -22;
 struct mos_data_pin **at=&pin->image->pins;
 while(*at&&*at!=pin)at=&(*at)->next;
 if(!*at)return -22;
 *at=pin->next;*pin=(struct mos_data_pin){0};return 0;
}
__attribute__((used,retain,visibility("default")))
int mos_data_image_retire(struct mos_data_image *i) {
 if(!i)return -22;if(i->pins)return -16;if(!i->phase)return 1;
 if(i->phase==MOS_DATA_IMAGE_UNCERTAIN)return i->error;
 if(i->phase==MOS_DATA_IMAGE_READY||i->phase==MOS_DATA_IMAGE_FAILED) {
  if(i->input.phase){int rc=mos_data_input_retire(&i->input);if(rc)return data_image_error(i,rc,1);}
  i->map=i->source->maps;i->bank=i->source->count;i->phase=MOS_DATA_IMAGE_RETIRE;
 }
 if(i->phase==MOS_DATA_IMAGE_UNMAPPING) {
  int rc=mos_role_gpu_poll(i->maps[i->map-1].ticket);if(!rc)return 0;
  if(rc<0)return data_image_error(i,rc,1);i->maps[i->map-1].ticket=0;i->phase=MOS_DATA_IMAGE_RETIRE;
 }
 if(i->phase!=MOS_DATA_IMAGE_RETIRE)return -16;
 if(i->map) {
  struct mos_program_mapping *m=&i->maps[i->map-1];int rc;
  if(m->ticket){rc=mos_role_gpu_unmap(m->ticket);if(rc==-11||rc==-16)return 0;
   if(rc)return data_image_error(i,rc,1);i->phase=MOS_DATA_IMAGE_UNMAPPING;return 0;}
  if(m->lease){rc=mos_role_gpu_va_release(m->lease);if(rc==-11)return 0;
   if(rc)return data_image_error(i,rc,1);m->lease=0;}
  i->map--;return 0;
 }
 if(i->bank){struct mos_program_resident *b=&i->banks[i->bank-1];
  if(b->allocated){int rc=mos_role_object_free(b->object);if(rc)return data_image_error(i,rc,1);b->allocated=0;}
  i->bank--;return 0;}
 *i=(struct mos_data_image){0};return 1;
}
