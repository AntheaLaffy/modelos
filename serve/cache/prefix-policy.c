/* SPDX-License-Identifier: MIT */
#include "prefix-cache.h"
int mos_prefix_choose_tier(const struct mos_prefix_cache *c,mos_mem_u64 bytes,mos_mem_u64 ram,
 enum mos_prefix_tier *out)
{
 if(!c||!out||!bytes)return -22;
 for(unsigned tier=0;tier<MOS_PREFIX_TIERS;tier++) {
  mos_mem_u64 available=c->capacity[tier]-c->used[tier];
  mos_mem_u64 ram_free=c->capacity[MOS_PREFIX_RAM]-c->used[MOS_PREFIX_RAM];
  if(ram>ram_free||bytes>available)continue;
  if(tier==MOS_PREFIX_RAM&&bytes>ram_free-ram)continue;
  *out=(enum mos_prefix_tier)tier;return 0;
 }
 return -28;
}
struct mos_prefix_entry *mos_prefix_victim(const struct mos_prefix_cache *c,enum mos_prefix_tier tier)
{
 if(!c||(unsigned)tier>=MOS_PREFIX_TIERS)return 0;
 struct mos_prefix_entry *best=0;
 for(struct mos_prefix_entry *e=c->entries;e;e=e->next)
  if(e->phase==MOS_PREFIX_READY&&!e->readers&&e->backing.tier==tier&&
     (!best||e->last_used<best->last_used))best=e;
 return best;
}
