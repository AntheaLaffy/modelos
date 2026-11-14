/* SPDX-License-Identifier: MIT */
#include <assert.h>
#include <stdio.h>
#include "prefix-cache.h"
static struct mos_prefix_move_op moving;
static struct mos_prefix_move_item move_item;
static int move_one(struct mos_prefix_entry *entry,struct mos_prefix_backing target)
{move_item=(struct mos_prefix_move_item){entry,target};return mos_prefix_move_begin(&moving,&move_item,1);}
int main(void)
{
 struct mos_prefix_identity id={1,2,3,4,5,6,7,8},bad=id;
 struct mos_prefix_cache cache;struct mos_prefix_node nodes[20];
 const mos_mem_u64 capacities[MOS_PREFIX_TIERS]={[MOS_PREFIX_VRAM]=8192,[MOS_PREFIX_RAM]=16384,[MOS_PREFIX_NVME]=32768};
 assert(!mos_prefix_cache_init(&cache,nodes,20,&id,capacities));
 mos_mem_u64 base=cache.used[MOS_PREFIX_RAM];
 mos_mem_u32 a[]={1,2},b[]={1,2,3,4},prompt[]={1,2,3,4,5};
 struct mos_prefix_entry one={0},two={0};struct mos_prefix_lease lease={0};
 struct mos_prefix_backing gpu={11,4096,MOS_PREFIX_VRAM},ram={12,4096,MOS_PREFIX_RAM},disk={13,8192,MOS_PREFIX_NVME};
 assert(!mos_prefix_save_begin(&cache,&one,&id,a,2,sizeof(a),2,4000,gpu));
 assert(cache.used[MOS_PREFIX_VRAM]==4096);
 assert(cache.used[MOS_PREFIX_RAM]==base+sizeof(one)+sizeof(a));
 assert(!mos_prefix_acquire(&cache,&id,prompt,5,&lease)); /* pending is invisible */
 assert(mos_prefix_remove(&one)==-16);
 assert(!mos_prefix_save_finish(&one,0));
 assert(!mos_prefix_save_begin(&cache,&two,&id,b,4,sizeof(b),4,4000,ram));
 assert(mos_prefix_acquire(&cache,&id,prompt,5,&lease)==1&&lease.entry==&one);
 assert(move_one(&one,disk)==-16&&mos_prefix_remove(&one)==-16);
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
 assert(!move_one(&two,disk));
 assert(cache.used[MOS_PREFIX_NVME]==8192&&cache.used[MOS_PREFIX_RAM]>base+4096);
 assert(mos_prefix_acquire(&cache,&id,prompt,5,&lease)==1&&lease.entry==&one);
 assert(!mos_prefix_release(&lease));
 assert(mos_prefix_move_finish(&moving,-5)==-5&&two.backing.handle==ram.handle);
 assert(!cache.used[MOS_PREFIX_NVME]);
 assert(!move_one(&two,disk));
 assert(!mos_prefix_move_finish(&moving,0)&&two.backing.tier==MOS_PREFIX_NVME);
 assert(cache.used[MOS_PREFIX_RAM]==base+sizeof(one)+sizeof(a)+sizeof(two)+sizeof(b));
 assert(mos_prefix_acquire(&cache,&id,prompt,5,&lease)==1&&lease.entry->backing.tier==MOS_PREFIX_NVME);
 assert(!mos_prefix_release(&lease));
 assert(mos_prefix_victim(&cache,MOS_PREFIX_VRAM)==&one);
 assert(mos_prefix_victim(&cache,MOS_PREFIX_NVME)==&two);
 assert(!mos_prefix_remove(&two)&&!cache.used[MOS_PREFIX_NVME]);
 assert(!mos_prefix_remove(&one)&&!cache.used[MOS_PREFIX_VRAM]&&cache.used[MOS_PREFIX_RAM]==base);
 /* MTP state reads the next token: a full dependency key still leaves
  * one MAIN input unconsumed, and must be reusable without cached logits. */
 assert(!mos_prefix_save_begin(&cache,&two,&id,b,4,sizeof(b),3,4000,ram));
 assert(!mos_prefix_save_finish(&two,0));
 assert(mos_prefix_acquire(&cache,&id,b,4,&lease)==1&&lease.entry==&two&&lease.entry->consumed==3);
 assert(!mos_prefix_release(&lease));
 mos_mem_u32 changed_lookahead[]={1,2,3,99};
 assert(!mos_prefix_acquire(&cache,&id,changed_lookahead,4,&lease)); /* same main prefix, different draft dependency */
 assert(!mos_prefix_remove(&two));
 assert(mos_prefix_save_begin(&cache,&two,&id,b,4,sizeof(b),5,4000,ram)==-22&&!two.cache);
 /* A batch reserves its aggregate targets before changing either source. */
 assert(!mos_prefix_save_begin(&cache,&one,&id,a,2,sizeof(a),2,4000,gpu));
 assert(!mos_prefix_save_finish(&one,0));
 assert(!mos_prefix_save_begin(&cache,&two,&id,b,4,sizeof(b),3,4000,ram));
 assert(!mos_prefix_save_finish(&two,0));
 struct mos_prefix_move_op batch={0};
 struct mos_prefix_move_item items[]={{&one,{21,20000,MOS_PREFIX_NVME}},{&two,{22,20000,MOS_PREFIX_NVME}}};
 mos_mem_u64 saved_epoch=cache.epoch;
 assert(mos_prefix_move_begin(&batch,items,2)==-28&&!batch.active&&cache.epoch==saved_epoch);
 assert(one.phase==MOS_PREFIX_READY&&two.phase==MOS_PREFIX_READY&&!cache.used[MOS_PREFIX_NVME]);
 items[0].target=(struct mos_prefix_backing){21,4096,MOS_PREFIX_RAM};
 items[1].target=(struct mos_prefix_backing){22,8192,MOS_PREFIX_NVME};
 assert(mos_prefix_acquire(&cache,&id,prompt,5,&lease)==1&&lease.entry==&two);
 assert(mos_prefix_move_begin(&batch,items,2)==-16&&!batch.active);
 assert(one.phase==MOS_PREFIX_READY&&two.phase==MOS_PREFIX_READY&&cache.epoch==saved_epoch);
 assert(!mos_prefix_release(&lease));
 assert(!mos_prefix_move_begin(&batch,items,2)&&batch.active);
 assert(cache.used[MOS_PREFIX_NVME]==8192&&one.phase==MOS_PREFIX_MOVING&&two.phase==MOS_PREFIX_MOVING);
 assert(!mos_prefix_acquire(&cache,&id,prompt,5,&lease));
 assert(mos_prefix_move_finish(&batch,-5)==-5&&!batch.active);
 assert(one.backing.tier==MOS_PREFIX_VRAM&&two.backing.tier==MOS_PREFIX_RAM&&!cache.used[MOS_PREFIX_NVME]);
 assert(!mos_prefix_move_begin(&batch,items,2));
 assert(!mos_prefix_move_finish(&batch,0)&&!batch.active);
 assert(one.backing.tier==MOS_PREFIX_RAM&&two.backing.tier==MOS_PREFIX_NVME);
 assert(mos_prefix_acquire(&cache,&id,b,4,&lease)==1&&lease.entry==&two&&lease.entry->consumed==3);
 assert(!mos_prefix_release(&lease));assert(!mos_prefix_remove(&two));assert(!mos_prefix_remove(&one));
 assert(cache.used[MOS_PREFIX_RAM]==base&&!cache.used[MOS_PREFIX_NVME]);
 /* Prefer the most reusable consumed state, not the longest dependency key. */
 assert(!mos_prefix_save_begin(&cache,&one,&id,a,2,sizeof(a),2,4000,gpu));
 assert(!mos_prefix_save_finish(&one,0));
 assert(!mos_prefix_save_begin(&cache,&two,&id,b,4,sizeof(b),1,4000,ram));
 assert(!mos_prefix_save_finish(&two,0));
 assert(mos_prefix_acquire(&cache,&id,prompt,5,&lease)==1&&lease.entry==&one);
 assert(!mos_prefix_release(&lease));
 assert(!mos_prefix_remove(&one));assert(!mos_prefix_remove(&two));
 /* Failed save/capacity/duplicate paths keep accounting and tree consistent. */
 assert(!mos_prefix_save_begin(&cache,&one,&id,a,2,sizeof(a),2,4000,gpu));
 assert(mos_prefix_save_begin(&cache,&two,&id,a,2,sizeof(a),2,4000,ram)==-17&&!two.cache);
 assert(mos_prefix_save_finish(&one,-125)==-125&&!one.cache);
 assert(cache.used[MOS_PREFIX_RAM]==base&&!cache.used[MOS_PREFIX_VRAM]);
 gpu.bytes=8193;
 assert(mos_prefix_save_begin(&cache,&one,&id,a,2,sizeof(a),2,4000,gpu)==-28&&!one.cache);
 enum mos_prefix_tier tier=MOS_PREFIX_VRAM;
 assert(!mos_prefix_choose_tier(&cache,8193,0,&tier)&&tier==MOS_PREFIX_RAM);
 assert(!mos_prefix_choose_tier(&cache,20000,0,&tier)&&tier==MOS_PREFIX_NVME);
 assert(mos_prefix_choose_tier(&cache,32769,0,&tier)==-28);
 cache.epoch=~(mos_mem_u64)0;gpu.bytes=4096;
 assert(mos_prefix_save_begin(&cache,&one,&id,a,2,sizeof(a),2,4000,gpu)==-75);
 assert(cache.used[MOS_PREFIX_RAM]==base);
 puts("prefix cache: MTP dependency/consumed positions, atomic batch Move fences, exact identity, leases, three-tier accounting PASS");
}
