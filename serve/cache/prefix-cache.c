/* SPDX-License-Identifier: MIT */
#include "prefix-cache.h"
#define MAX_U64 (~(mos_mem_u64)0)
static int same(const struct mos_prefix_identity *a,const struct mos_prefix_identity *b)
{
 return a&&b&&a->image==b->image&&a->model_generation==b->model_generation&&
  a->storage_owner==b->storage_owner&&a->storage_generation==b->storage_generation&&
  a->layout==b->layout&&a->tokenizer==b->tokenizer&&a->adapter==b->adapter&&a->scope==b->scope;
}
static int fits(const struct mos_prefix_cache *c,enum mos_prefix_tier tier,mos_mem_u64 bytes)
{return (unsigned)tier<MOS_PREFIX_TIERS&&bytes<=c->capacity[tier]-c->used[tier];}
static int backing_ok(struct mos_prefix_backing b,mos_mem_u64 payload)
{return (unsigned)b.tier<MOS_PREFIX_TIERS&&b.handle&&b.bytes>=payload;}
int mos_prefix_cache_init(struct mos_prefix_cache *c,struct mos_prefix_node *nodes,mos_mem_u32 count,
 const struct mos_prefix_identity *id,const mos_mem_u64 capacity[MOS_PREFIX_TIERS])
{
 if(!c||!id||!capacity||(!nodes&&count))return -22;
 mos_mem_u64 ram=sizeof(*c)+(mos_mem_u64)count*sizeof(*nodes);
 if(ram>capacity[MOS_PREFIX_RAM])return -28;
 *c=(struct mos_prefix_cache){.identity=*id};
 for(unsigned i=0;i<MOS_PREFIX_TIERS;i++)c->capacity[i]=capacity[i];
 c->used[MOS_PREFIX_RAM]=ram;mos_prefix_index_init(&c->index,nodes,count);return 0;
}
int mos_prefix_save_begin(struct mos_prefix_cache *c,struct mos_prefix_entry *e,
 const struct mos_prefix_identity *id,const mos_mem_u32 *tokens,mos_mem_u64 length,mos_mem_u64 key_bytes,
 mos_mem_u64 payload,struct mos_prefix_backing b)
{
 if(!c||!e||!tokens||!length||!payload||!backing_ok(b,payload))return -22;
 if(!same(&c->identity,id))return -116;
 if(e->cache||e->phase!=MOS_PREFIX_EMPTY)return -16;
 if(length>MAX_U64/sizeof(*tokens)||key_bytes<length*sizeof(*tokens)||
    key_bytes>MAX_U64-sizeof(*e))return -75;
 mos_mem_u64 metadata=key_bytes+sizeof(*e),ram=metadata;
 if(b.tier==MOS_PREFIX_RAM) {
  if(b.bytes>MAX_U64-ram)return -75;
  ram+=b.bytes;
 }
 if(!fits(c,MOS_PREFIX_RAM,ram)||
    (b.tier!=MOS_PREFIX_RAM&&!fits(c,b.tier,b.bytes)))return -28;
 if(c->epoch==MAX_U64||c->clock==MAX_U64)return -75;
 int rc=mos_prefix_index_insert(&c->index,tokens,length,e);if(rc)return rc;
 *e=(struct mos_prefix_entry){.cache=c,.next=c->entries,.tokens=tokens,.length=length,
  .metadata_bytes=metadata,.payload_bytes=payload,.epoch=++c->epoch,.last_used=++c->clock,
  .backing=b,.phase=MOS_PREFIX_SAVING};
 c->entries=e;c->used[MOS_PREFIX_RAM]+=metadata;c->used[b.tier]+=b.bytes;return 0;
}
static void erase(struct mos_prefix_entry *e)
{
 struct mos_prefix_cache *c=e->cache;
 mos_prefix_index_remove(&c->index,e->tokens,e->length);
 struct mos_prefix_entry **p=&c->entries;while(*p!=e)p=&(*p)->next;
 *p=e->next;c->used[MOS_PREFIX_RAM]-=e->metadata_bytes;c->used[e->backing.tier]-=e->backing.bytes;
 *e=(struct mos_prefix_entry){0};
}
int mos_prefix_save_finish(struct mos_prefix_entry *e,int result)
{
 if(!e||!e->cache||e->phase!=MOS_PREFIX_SAVING||result>0)return -22;
 if(result){erase(e);return result;}
 e->phase=MOS_PREFIX_READY;return 0;
}
int mos_prefix_acquire(struct mos_prefix_cache *c,const struct mos_prefix_identity *id,
 const mos_mem_u32 *tokens,mos_mem_u64 length,struct mos_prefix_lease *lease)
{
 if(!c||!lease||(!tokens&&length))return -22;
 if(lease->entry)return -16;
 if(!same(&c->identity,id))return -116;
 if(length<2)return 0;
 const struct mos_prefix_node *n=mos_prefix_index_longest(&c->index,tokens,length-1);
 for(;n;n=n->parent)if(n->value) {
  struct mos_prefix_entry *e=n->value;
  if(e->phase!=MOS_PREFIX_READY)continue;
  if(e->readers==~(mos_mem_u32)0||c->clock==MAX_U64)return -75;
  e->readers++;e->last_used=++c->clock;
  *lease=(struct mos_prefix_lease){e,e->epoch};return 1;
 }
 return 0;
}
int mos_prefix_release(struct mos_prefix_lease *lease)
{
 if(!lease||!lease->entry)return -22;
 struct mos_prefix_entry *e=lease->entry;
 if(!e->cache||e->epoch!=lease->epoch||!e->readers)return -116;
 e->readers--;*lease=(struct mos_prefix_lease){0};return 0;
}
int mos_prefix_remove(struct mos_prefix_entry *e)
{
 if(!e||!e->cache)return -22;
 if(e->phase!=MOS_PREFIX_READY||e->readers)return -16;
 erase(e);return 0;
}
int mos_prefix_move_begin(struct mos_prefix_entry *e,struct mos_prefix_backing target)
{
 if(!e||!e->cache||!backing_ok(target,e->payload_bytes))return -22;
 if(e->phase!=MOS_PREFIX_READY||e->readers)return -16;
 if(target.tier==e->backing.tier||target.handle==e->backing.handle)return -22;
 struct mos_prefix_cache *c=e->cache;
 if(!fits(c,target.tier,target.bytes))return -28;
 if(c->epoch==MAX_U64)return -75;
 e->target=target;e->next_epoch=++c->epoch;e->phase=MOS_PREFIX_MOVING;
 c->used[target.tier]+=target.bytes;return 0;
}
int mos_prefix_move_finish(struct mos_prefix_entry *e,int result)
{
 if(!e||!e->cache||e->phase!=MOS_PREFIX_MOVING||result>0)return -22;
 struct mos_prefix_cache *c=e->cache;
 if(result)c->used[e->target.tier]-=e->target.bytes;
 else {
  c->used[e->backing.tier]-=e->backing.bytes;e->backing=e->target;e->epoch=e->next_epoch;
 }
 e->target=(struct mos_prefix_backing){0};e->next_epoch=0;e->phase=MOS_PREFIX_READY;return result;
}
