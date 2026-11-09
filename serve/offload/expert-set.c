/* SPDX-License-Identifier: MIT */
/* Canonical Image TU supplies role_va/string primitives. */
#include "expert-set.h"
#define EXPERT_SET_API __attribute__((used,retain,visibility("default")))
static int expert_set_fail(struct mos_expert_set *s,int rc)
{rc=rc<0?rc:-5;s->result=rc;s->state=rc==-117?MOS_EXPERT_SET_QUARANTINED:MOS_EXPERT_SET_FAILED;return rc;}
static void expert_set_bounds(const struct mos_expert_set *s,mos_u32 layer,mos_u32 *first,mos_u32 *end)
{
 *first=0;for(mos_u32 l=0;l<layer;l++)*first+=s->layers[l].ram_slots;
 *end=*first+s->layers[layer].ram_slots;
}
static mos_u32 expert_set_find(const struct mos_expert_set *s,mos_u32 layer,mos_u32 expert)
{
 mos_u32 first,end;expert_set_bounds(s,layer,&first,&end);
 for(mos_u32 n=first;n<end;n++)if(s->entries[n].state!=MOS_EXPERT_ENTRY_EMPTY&&s->entries[n].expert==expert)return n;
 return s->capacity;
}
/* A cache view and its group member describe one backing. Never retire a
 * CPU view while a device graph still holds that member's read lease. */
static struct mos_residency *expert_set_member(const struct mos_expert_set *s,const struct mos_expert_entry *e)
{return s->group?s->group->table+(mos_u64)e->layer*s->layers[e->layer].experts+e->expert:0;}
static int expert_set_pinned(const struct mos_expert_set *s,const struct mos_expert_entry *e)
{
 if(e->state==MOS_EXPERT_ENTRY_EMPTY)return 0;
 const struct mos_residency *r=expert_set_member(s,e);return r&&(r->readers||r->moving);
}
static void expert_set_unpublish(struct mos_expert_set *s,struct mos_expert_entry *e)
{
 if(e->state==MOS_EXPERT_ENTRY_EMPTY)return;
 struct mos_residency *r=expert_set_member(s,e);if(!r)return;
 r->flags&=~MOS_MEMORY_RAM;r->cpu=0;r->ram_gpu_va=0;r->ram_offset=0;r->ram_allocation=0;r->epoch++;
}
static void expert_set_publish(struct mos_expert_set *s,struct mos_expert_entry *e)
{
 struct mos_residency *r=expert_set_member(s,e);if(!r)return;
 r->cpu=(mos_u64)(unsigned long)e->ram;r->bytes=e->bytes;
 r->ram_allocation=e->object.slot;r->ram_offset=e->offset;
 r->ram_gpu_va=e->gpu;
 r->epoch++;__atomic_thread_fence(__ATOMIC_RELEASE);r->flags|=MOS_MEMORY_RAM;
}
EXPERT_SET_API int mos_expert_set_bind(struct mos_expert_set *s,const struct mos_expert_layer *layers,
 mos_u32 count,struct mos_expert_entry *entries,mos_u32 capacity,mos_u32 slot)
{
 if(!s||!layers||!count||!entries||!capacity||slot>=MOS_OFFLOAD_IMAGE_SLOTS)return -22;
 if(s->layer_count)return -16;
 for(mos_u32 n=0;n<capacity;n++)if(entries[n].state!=MOS_EXPERT_ENTRY_EMPTY)return -16;
 for(mos_u32 n=0;n<count;n++){
  const struct mos_expert_layer *l=layers+n;struct mos_source_expert_part parts[3];
  if(!l->experts||!l->format||!l->tensors[0]||l->tensors[0]->shape[2]!=l->experts||
     mos_source_expert_parts(l->tensors,l->format,0,parts)||
     mos_source_expert_parts(l->tensors,l->format,l->experts-1,parts))return -22;
 }
 *s=(struct mos_expert_set){.layers=layers,.layer_count=count,.entries=entries,.capacity=capacity,.slot=slot};return 0;
}
EXPERT_SET_API mos_u64 mos_expert_set_pack(const struct mos_expert_set *s,struct mos_expert_cursor *c,
 const struct mos_expert_backing *b,struct mos_expert_entry *entries)
{
 mos_u64 offset=0;
 while(c->layer<s->layer_count) {
  const struct mos_expert_layer *l=s->layers+c->layer;
  if(c->slot==l->ram_slots){c->layer++;c->slot=0;continue;}
  mos_u64 n=l->format->blob_bytes,fit=(b->bytes-offset)/n;
  mos_u32 count=l->ram_slots-c->slot;if(fit<count)count=fit;
  if(!count)break;
  if(entries)for(mos_u32 k=0;k<count;k++)entries[c->view+k]=(struct mos_expert_entry){
   .object=b->object,.ram=(unsigned char *)b->ram+offset+n*k,
   .gpu=b->gpu?b->gpu+offset+n*k:0,.bytes=n,.offset=b->offset+offset+n*k,.layer=c->layer};
  offset+=n*count;c->slot+=count;c->view+=count;
 }
 return offset;
}
EXPERT_SET_API int mos_expert_set_backing(struct mos_expert_set *s,const struct mos_expert_backing *banks,mos_u32 count)
{
 if(!s||(!banks&&count)||s->borrowed||s->state!=MOS_EXPERT_SET_IDLE)return -22;
 mos_u64 views=0,bytes=0;
 for(mos_u32 l=0;l<s->layer_count;l++)views+=s->layers[l].ram_slots;
 if(views>s->capacity)return -28;
 struct mos_expert_cursor cursor={0};
 for(mos_u32 k=0;k<count;k++) {
  const struct mos_expert_backing *b=banks+k;
  if((!b->ram&&b->bytes)||b->bytes>~0UL-(unsigned long)b->ram||
     (b->gpu&&b->bytes>~(mos_u64)0-b->gpu)||b->bytes>~(mos_u64)0-b->offset||b->bytes>~(mos_u64)0-bytes)return -22;
  bytes+=b->bytes;mos_expert_set_pack(s,&cursor,b,0);
 }
 /* Empty layers require no physical bank. */
 const struct mos_expert_backing empty={0};mos_expert_set_pack(s,&cursor,&empty,0);
 if(cursor.layer!=s->layer_count)return -28;
 cursor=(struct mos_expert_cursor){0};
 for(mos_u32 k=0;k<count;k++)mos_expert_set_pack(s,&cursor,banks+k,s->entries);
 s->capacity=views;s->allocated_bytes=bytes;return 0;
}
EXPERT_SET_API int mos_expert_set_post(struct mos_expert_set *s,mos_u32 layer,const int *ids,mos_u32 count)
{
 if(!s||!s->layer_count||layer>=s->layer_count||(!ids&&count))return -22;
 if(s->borrowed||(s->state!=MOS_EXPERT_SET_IDLE&&s->state!=MOS_EXPERT_SET_READY))return -16;
 /* Validate the entire route before changing cache metadata. Duplicate IDs
  * consume one admitted entry regardless of the number of routing rows. */
 mos_u32 size=0;
 for(mos_u32 n=0;n<count;n++){
  if(ids[n]<0||(mos_u32)ids[n]>=s->layers[layer].experts)return -22;
  mos_u32 j=0;for(;j<n;j++)if(ids[j]==ids[n])break;
  if(j==n)size++;
 }
 mos_u32 first,end;expert_set_bounds(s,layer,&first,&end);
 if(size>end-first)return -28;
 for(mos_u32 n=first;n<end;n++)s->entries[n].selected=0;
 for(mos_u32 n=0;n<count;n++){
  mos_u32 at=expert_set_find(s,layer,ids[n]);
  if(at<s->capacity)s->entries[at].selected=1;
 }
 /* Admit replacements before changing any key. Existing route hits and
  * members retained by an earlier GPU read remain protected. */
 mos_u32 missing=size,available=0;
 for(mos_u32 n=first;n<end;n++) {
  struct mos_expert_entry *e=s->entries+n;
  if(e->selected)missing--;
  else if(!expert_set_pinned(s,e))available++;
 }
 if(missing>available)return -16;
 size=0;
 for(mos_u32 n=0;n<count;n++){
  mos_u32 j=0;for(;j<n;j++)if(ids[j]==ids[n])break;
  if(j!=n)continue;
  mos_u32 at=expert_set_find(s,layer,ids[n]);
  if(at==s->capacity){
   mos_u32 victim=s->capacity;
   for(mos_u32 k=first;k<end;k++){
    struct mos_expert_entry *e=s->entries+k;
    if(e->selected||e->layer!=layer||expert_set_pinned(s,e))continue;
    if(e->state==MOS_EXPERT_ENTRY_EMPTY){victim=k;break;}
    if(victim==s->capacity||s->clock-e->age>s->clock-s->entries[victim].age)victim=k;
   }
   at=victim;struct mos_expert_entry *e=s->entries+at;
   expert_set_unpublish(s,e);
   e->layer=layer;e->expert=ids[n];
   e->state=e->state==MOS_EXPERT_ENTRY_EMPTY?MOS_EXPERT_ENTRY_PLANNED:MOS_EXPERT_ENTRY_REPLACING;
  }
  s->entries[at].selected=++size;s->entries[at].age=++s->clock;
 }
 s->count=size;s->cursor=0;s->active=0;
 s->layer=layer;s->result=0;s->state=MOS_EXPERT_SET_LOADING;return 0;
}

EXPERT_SET_API int mos_expert_set_poll(struct mos_expert_set *s)
{
 if(!s||!s->layer_count)return -22;
 if(s->state==MOS_EXPERT_SET_READY)return 1;
 if(s->state==MOS_EXPERT_SET_FAILED||s->state==MOS_EXPERT_SET_QUARANTINED)return s->result;
 if(s->state!=MOS_EXPERT_SET_LOADING)return -16;
 if(s->active){
  struct mos_expert_entry *e=s->entries+s->active-1;int rc=mos_expert_input_poll(&s->input);
  if(!rc)return 0;
  if(rc!=1){
   if(rc!=-117&&!mos_expert_input_retire(&s->input))s->active=0;
   else rc=-117;
   return expert_set_fail(s,rc);
  }
  if(s->input.copied_bytes!=e->bytes||mos_expert_input_retire(&s->input))return expert_set_fail(s,-117);
  e->state=MOS_EXPERT_ENTRY_READY;expert_set_publish(s,e);s->loads++;s->source_bytes+=e->bytes;s->cursor++;s->active=0;return 0;
 }
 if(s->cursor==s->count){s->state=MOS_EXPERT_SET_READY;return 1;}
 mos_u32 at,end;expert_set_bounds(s,s->layer,&at,&end);
 for(;at<end;at++)if(s->entries[at].selected==s->cursor+1)break;
 if(at==end)return expert_set_fail(s,-5);
 struct mos_expert_entry *e=s->entries+at;
 if(e->state==MOS_EXPERT_ENTRY_READY){s->hits++;s->cursor++;return 0;}
 if(e->state==MOS_EXPERT_ENTRY_REPLACING){
  s->evictions++;e->state=MOS_EXPERT_ENTRY_PLANNED;return 0;
 }
 if(e->state!=MOS_EXPERT_ENTRY_PLANNED)return expert_set_fail(s,-5);
 const struct mos_expert_layer *l=s->layers+s->layer;
 if(!e->ram||e->bytes!=l->format->blob_bytes)return expert_set_fail(s,-28);
 e->state=MOS_EXPERT_ENTRY_OWNED;
 int rc;
 rc=mos_expert_input_start(&s->input,l->tensors,l->format,e->expert,s->slot,e->ram,e->bytes);
 if(rc)return expert_set_fail(s,rc);
 s->active=at+1;return 0;
}
EXPERT_SET_API int mos_expert_set_acquire(struct mos_expert_set *s)
{
 if(!s||s->state!=MOS_EXPERT_SET_READY||s->borrowed)return -16;
 s->borrowed=1;return 0;
}
EXPERT_SET_API int mos_expert_set_get(const struct mos_expert_set *s,mos_u32 layer,mos_u32 expert,
 const void **ram,mos_u64 *bytes,struct mos_object_id *object)
{
 if(!s||!ram||!bytes||layer>=s->layer_count)return -22;
 if(!s->borrowed||s->state!=MOS_EXPERT_SET_READY)return -16;
 mos_u32 n=expert_set_find(s,layer,expert);if(n==s->capacity||s->entries[n].state!=MOS_EXPERT_ENTRY_READY)return -61;
 const struct mos_expert_entry *e=s->entries+n;*ram=e->ram;*bytes=e->bytes;if(object)*object=e->object;return 0;
}
EXPERT_SET_API int mos_expert_set_put(struct mos_expert_set *s)
{
 if(!s||!s->borrowed)return -116;
 s->borrowed=0;return 0;
}
EXPERT_SET_API int mos_expert_set_exchange(struct mos_expert_set *s,mos_u32 index,mos_u32 expert,
 struct mos_expert_backing *spare)
{
 if(!s||!spare||index>=s->capacity)return -22;
 if(s->borrowed||s->active||s->state==MOS_EXPERT_SET_LOADING||s->state==MOS_EXPERT_SET_QUARANTINED)return -16;
 struct mos_expert_entry *e=s->entries+index;
 if(e->layer>=s->layer_count||expert>=s->layers[e->layer].experts||spare->bytes!=e->bytes||!spare->ram||!spare->gpu)return -22;
 struct mos_expert_backing previous={e->object,e->ram,e->bytes,e->gpu,e->offset};
 e->object=spare->object;e->ram=spare->ram;e->gpu=spare->gpu;e->offset=spare->offset;
 e->expert=expert;e->age=0;e->selected=0;e->state=MOS_EXPERT_ENTRY_READY;
 *spare=previous;return 0;
}
EXPERT_SET_API int mos_expert_set_clear(struct mos_expert_set *s)
{
 if(!s||!s->layer_count)return -22;
 if(s->borrowed||s->state==MOS_EXPERT_SET_LOADING||s->state==MOS_EXPERT_SET_QUARANTINED||s->active)return -16;
 for(mos_u32 n=0;n<s->capacity;n++)if(s->entries[n].state!=MOS_EXPERT_ENTRY_EMPTY){
  struct mos_expert_entry *e=s->entries+n;
  if(expert_set_pinned(s,e))return -16;
  expert_set_unpublish(s,e);e->state=MOS_EXPERT_ENTRY_EMPTY;e->selected=0;e->expert=0;e->age=0;return 0;
 }
 s->state=MOS_EXPERT_SET_IDLE;s->result=0;s->count=s->cursor=0;return 1;
}
#undef EXPERT_SET_API
