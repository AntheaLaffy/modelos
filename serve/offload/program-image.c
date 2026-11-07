/* SPDX-License-Identifier: MIT */
#include "program-image.h"
#include "moves.h"
extern int role_image_source_restore_post(mos_u32);
extern int role_image_source_restore_poll(mos_u32);
extern int role_image_source_acquire(mos_u32,struct mos_object_id *,mos_u64 *);
extern int role_image_source_put(mos_u32);
extern int role_image_source_release(mos_u32);
extern void *mos_owner_ram_address(struct mos_object_id,mos_u64);
static int program_error(struct mos_program_image *p,int error,int uncertain) {
 p->error=error;p->phase=uncertain?MOS_PROGRAM_UNCERTAIN:MOS_PROGRAM_FAILED;return error;
}
__attribute__((used,retain,visibility("default")))
int mos_program_image_start(struct mos_program_image *p,const struct mos_program_source *s,
 mos_u32 slot,struct mos_program_resident *banks,mos_u32 capacity,
 struct mos_program_mapping *maps,mos_u32 map_capacity) {
 if(!p||p->phase||!s||!s->bytes||!s->banks||!s->aliases||!s->count||!s->maps||
    !banks||!maps||capacity<s->count||map_capacity<s->maps)return -22;
 mos_u64 end=0;mos_u32 next=0;
 for(mos_u32 i=0;i<s->count;i++) {
  const struct mos_program_bank *b=&s->banks[i];
  if(banks[i].allocated||!b->bytes||(b->bytes&4095)||b->source!=end||b->bytes>s->bytes-end||
     b->first!=next||!b->count||b->count>s->maps-next)return -22;
  end+=b->bytes;next+=b->count;
  for(mos_u32 j=b->first;j<next;j++) {
   const struct mos_program_alias *a=&s->aliases[j];
   if(maps[j].lease||maps[j].ticket||a->bank!=i||a->reserved||!a->va||a->va&4095||
      a->va>=(1ULL<<47)||b->bytes>(1ULL<<47)-a->va)return -22;
   for(mos_u32 k=0;k<j;k++) {
    const struct mos_program_alias *old=&s->aliases[k];
    if(a->va<old->va+s->banks[old->bank].bytes&&old->va<a->va+b->bytes)return -22;
   }
  }
 }
 if(end!=s->bytes||next!=s->maps)return -22;
 *p=(struct mos_program_image){.source=s,.banks=banks,.maps=maps,.slot=slot,.phase=MOS_PROGRAM_RESTORE};
 return 0;
}
__attribute__((used,retain,visibility("default")))
int mos_program_image_poll(struct mos_program_image *p) {
 if(!p||!p->source)return -22;
 const struct mos_program_source *s=p->source;int rc;mos_u64 address,bytes;
 switch(p->phase) {
 case MOS_PROGRAM_RESTORE:
  if(!mos_offload_image_location(p->slot,&address,&bytes)){p->phase=MOS_PROGRAM_ACQUIRE;return 0;}
  rc=role_image_source_restore_post(p->slot);if(rc==-16||rc==-11)return 0;
  if(rc)return program_error(p,rc,0);p->phase=MOS_PROGRAM_RESTORING;return 0;
 case MOS_PROGRAM_RESTORING:
  rc=role_image_source_restore_poll(p->slot);if(!rc)return 0;
  if(rc<0)return program_error(p,rc,1);p->phase=MOS_PROGRAM_ACQUIRE;return 0;
 case MOS_PROGRAM_ACQUIRE:
  rc=role_image_source_acquire(p->slot,&p->input,&bytes);if(rc)return program_error(p,rc,0);
  p->borrowed=1;if(bytes!=s->bytes)return program_error(p,-22,0);
  p->bytes=mos_owner_ram_address(p->input,bytes);if(!p->bytes)return program_error(p,-22,0);
  p->phase=MOS_PROGRAM_ALLOCATE;return 0;
 case MOS_PROGRAM_ALLOCATE:
  if(p->bank==s->count) {
   rc=role_image_source_put(p->slot);if(rc)return program_error(p,rc,1);p->borrowed=0;
   rc=role_image_source_release(p->slot);if(rc)return program_error(p,rc,1);
   p->bytes=0;p->phase=MOS_PROGRAM_READY;return 1;
  }
  rc=mos_role_ram_alloc(4,s->banks[p->bank].bytes,4096,&p->banks[p->bank].object);
  if(rc)return program_error(p,rc,0);p->banks[p->bank].allocated=1;
  p->copied=0;p->phase=MOS_PROGRAM_COPY;return 0;
 case MOS_PROGRAM_COPY: {
  const struct mos_program_bank *b=&s->banks[p->bank];
  unsigned char *target=mos_owner_ram_address(p->banks[p->bank].object,b->bytes);
  if(!target)return program_error(p,-22,0);
  mos_u64 n=b->bytes-p->copied;if(n>65536)n=65536;
  for(mos_u64 i=0;i<n;i++)target[p->copied+i]=p->bytes[b->source+p->copied+i];
  p->copied+=n;if(p->copied==b->bytes){p->map=b->first;p->phase=MOS_PROGRAM_LEASE;}return 0;
 }
 case MOS_PROGRAM_LEASE:
  if(p->map==s->banks[p->bank].first+s->banks[p->bank].count){p->bank++;p->phase=MOS_PROGRAM_ALLOCATE;return 0;}
  rc=mos_role_gpu_va_acquire_at(s->aliases[p->map].va,s->banks[p->bank].bytes,&p->maps[p->map].lease);
  if(rc)return program_error(p,rc,rc==-5||rc==-117);p->phase=MOS_PROGRAM_MAP;return 0;
 case MOS_PROGRAM_MAP:
  rc=mos_role_gpu_map(p->banks[p->bank].object,s->aliases[p->map].va,&p->maps[p->map].ticket);
  if(rc)return program_error(p,rc,rc==-5||rc==-117);p->phase=MOS_PROGRAM_MAPPING;return 0;
 case MOS_PROGRAM_MAPPING:
  rc=mos_role_gpu_poll(p->maps[p->map].ticket);if(!rc)return 0;
  if(rc<0)return program_error(p,rc,1);p->map++;p->phase=MOS_PROGRAM_LEASE;return 0;
 case MOS_PROGRAM_READY:return 1;
 case MOS_PROGRAM_FAILED:case MOS_PROGRAM_UNCERTAIN:return p->error;
 default:return -16;
 }
}
__attribute__((used,retain,visibility("default")))
int mos_program_image_retire(struct mos_program_image *p) {
 if(!p)return -22;if(!p->phase)return 1;
 if(p->phase==MOS_PROGRAM_UNCERTAIN)return p->error;
 if(p->phase==MOS_PROGRAM_READY||p->phase==MOS_PROGRAM_FAILED) {
  p->map=p->source->maps;p->bank=p->source->count;p->phase=MOS_PROGRAM_RETIRE;
 }
 if(p->phase==MOS_PROGRAM_UNMAPPING) {
  int rc=mos_role_gpu_poll(p->maps[p->map-1].ticket);if(!rc)return 0;
  if(rc<0)return program_error(p,rc,1);p->maps[p->map-1].ticket=0;p->phase=MOS_PROGRAM_RETIRE;
 }
 if(p->phase!=MOS_PROGRAM_RETIRE)return -16;
 if(p->map) {
  struct mos_program_mapping *m=&p->maps[p->map-1];int rc;
  if(m->ticket) {
   rc=mos_role_gpu_unmap(m->ticket);if(rc==-11||rc==-16)return 0;
   if(rc)return program_error(p,rc,1);p->phase=MOS_PROGRAM_UNMAPPING;return 0;
  }
  if(m->lease){rc=mos_role_gpu_va_release(m->lease);if(rc==-11)return 0;
   if(rc)return program_error(p,rc,1);m->lease=0;}
  p->map--;return 0;
 }
 if(p->bank) {
  struct mos_program_resident *b=&p->banks[p->bank-1];
  if(b->allocated){int rc=mos_role_object_free(b->object);if(rc)return program_error(p,rc,1);b->allocated=0;}
  p->bank--;return 0;
 }
 if(p->borrowed){int rc=role_image_source_put(p->slot);if(rc)return program_error(p,rc,1);p->borrowed=0;
  rc=role_image_source_release(p->slot);if(rc)return program_error(p,rc,1);}
 *p=(struct mos_program_image){0};return 1;
}
