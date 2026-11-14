/* SPDX-License-Identifier: MIT */
#include <assert.h>
#include <stdio.h>
#include "../serve/cache/prefix-cache.h"
int main(void)
{
 struct mos_prefix_identity id={1,2,3,4,5,6,7,8},bad=id;
 struct mos_prefix_cache cache;struct mos_prefix_node nodes[20];
 const mos_mem_u64 capacities[]={8192,16384,32768};
 assert(!mos_prefix_cache_init(&cache,nodes,20,&id,capacities));
 mos_mem_u64 base=cache.used[MOS_PREFIX_RAM];
 mos_mem_u32 a[]={1,2},b[]={1,2,3,4},prompt[]={1,2,3,4,5};
 struct mos_prefix_entry one={0},two={0};struct mos_prefix_lease lease={0};
 struct mos_prefix_backing gpu={11,4096,MOS_PREFIX_VRAM},ram={12,4096,MOS_PREFIX_RAM},disk={13,8192,MOS_PREFIX_NVME};
 assert(!mos_prefix_save_begin(&cache,&one,&id,a,2,sizeof(a),4000,gpu));
 assert(cache.used[MOS_PREFIX_VRAM]==4096);
 assert(cache.used[MOS_PREFIX_RAM]==base+sizeof(one)+sizeof(a));
 assert(!mos_prefix_acquire(&cache,&id,prompt,5,&lease)); /* pending is invisible */
 assert(mos_prefix_remove(&one)==-16);
 assert(!mos_prefix_save_finish(&one,0));
 assert(!mos_prefix_save_begin(&cache,&two,&id,b,4,sizeof(b),4000,ram));
 assert(mos_prefix_acquire(&cache,&id,prompt,5,&lease)==1&&lease.entry==&one);
 assert(mos_prefix_move_begin(&one,disk)==-16&&mos_prefix_remove(&one)==-16);
 struct mos_prefix_lease stale=lease;stale.epoch++;
 assert(mos_prefix_release(&stale)==-116&&one.readers==1);
 assert(!mos_prefix_release(&lease));
 assert(!mos_prefix_save_finish(&two,0));
 /* Exact whole-prompt checkpoint cannot stand in for saved logits. */
 assert(mos_prefix_acquire(&cache,&id,b,4,&lease)==1&&lease.entry==&one);
 assert(!mos_prefix_release(&lease));
 assert(mos_prefix_acquire(&cache,&id,prompt,5,&lease)==1&&lease.entry==&two);
 assert(!mos_prefix_release(&lease));
 /* Every identity component independently isolates model/storage/scope. */
 for(unsigned field=0;field<8;field++) {
  bad=id;
  mos_mem_u64 *parts[]={&bad.image,&bad.model_generation,&bad.storage_owner,&bad.storage_generation,
   &bad.layout,&bad.tokenizer,&bad.adapter,&bad.scope};
  (*parts[field])++;
  assert(mos_prefix_acquire(&cache,&bad,prompt,5,&lease)==-116);
 }
 assert(!mos_prefix_move_begin(&two,disk));
 assert(cache.used[MOS_PREFIX_NVME]==8192&&cache.used[MOS_PREFIX_RAM]>base+4096);
 assert(mos_prefix_acquire(&cache,&id,prompt,5,&lease)==1&&lease.entry==&one);
 assert(!mos_prefix_release(&lease));
 assert(mos_prefix_move_finish(&two,-5)==-5&&two.backing.handle==ram.handle);
 assert(!cache.used[MOS_PREFIX_NVME]);
 assert(!mos_prefix_move_begin(&two,disk));
 assert(!mos_prefix_move_finish(&two,0)&&two.backing.tier==MOS_PREFIX_NVME);
 assert(cache.used[MOS_PREFIX_RAM]==base+sizeof(one)+sizeof(a)+sizeof(two)+sizeof(b));
 assert(mos_prefix_acquire(&cache,&id,prompt,5,&lease)==1&&lease.entry->backing.tier==MOS_PREFIX_NVME);
 assert(!mos_prefix_release(&lease));
 assert(mos_prefix_victim(&cache,MOS_PREFIX_VRAM)==&one);
 assert(mos_prefix_victim(&cache,MOS_PREFIX_NVME)==&two);
 assert(!mos_prefix_remove(&two)&&!cache.used[MOS_PREFIX_NVME]);
 assert(!mos_prefix_remove(&one)&&!cache.used[MOS_PREFIX_VRAM]&&cache.used[MOS_PREFIX_RAM]==base);
 /* Failed save/capacity/duplicate paths keep accounting and tree consistent. */
 assert(!mos_prefix_save_begin(&cache,&one,&id,a,2,sizeof(a),4000,gpu));
 assert(mos_prefix_save_begin(&cache,&two,&id,a,2,sizeof(a),4000,ram)==-17&&!two.cache);
 assert(mos_prefix_save_finish(&one,-125)==-125&&!one.cache);
 assert(cache.used[MOS_PREFIX_RAM]==base&&!cache.used[MOS_PREFIX_VRAM]);
 gpu.bytes=8193;
 assert(mos_prefix_save_begin(&cache,&one,&id,a,2,sizeof(a),4000,gpu)==-28&&!one.cache);
 enum mos_prefix_tier tier=MOS_PREFIX_VRAM;
 assert(!mos_prefix_choose_tier(&cache,8193,0,&tier)&&tier==MOS_PREFIX_RAM);
 assert(!mos_prefix_choose_tier(&cache,20000,0,&tier)&&tier==MOS_PREFIX_NVME);
 assert(mos_prefix_choose_tier(&cache,32769,0,&tier)==-28);
 cache.epoch=~(mos_mem_u64)0;gpu.bytes=4096;
 assert(mos_prefix_save_begin(&cache,&one,&id,a,2,sizeof(a),4000,gpu)==-75);
 assert(cache.used[MOS_PREFIX_RAM]==base);
 puts("prefix cache: save/move fences, exact identity, leases, three-tier accounting PASS");
}
