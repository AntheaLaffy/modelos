#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Actual placement loop + actual Move and Expert exchange, controlled ordered DMA fences."""
from pathlib import Path
import subprocess,tempfile
ROOT=Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0,str(ROOT))
from serve.offload.checkpoint_test_support import placement_object
s=(ROOT/'serve/offload/model.c').read_text()
def function(name):
 start=s.index('static int '+name+'(');a=s.index('{',start);depth=1;end=a+1
 while depth:
  depth+=(s[end]=='{')-(s[end]=='}');end+=1
 return s[start:end]+'\n'
pair=s[s.index('struct expert_placement_pair {'):s.index('struct joint_owner {')]
prefix=r'''
#include <stdint.h>
typedef uint8_t u8;typedef uint32_t u32;typedef uint64_t u64;
#define main original_expert_set_test
#include "tests/expert-set.c"
#undef main
#include <errno.h>
#include "os/mem/placement/placement.h"
#include "serve/offload/residency.h"
#include "os/engine/policy/policy.h"
#include "serve/gpu-native/native.h"
#define ARRAY_SIZE(a) (sizeof(a)/sizeof((a)[0]))
#define max_t(t,a,b) ((t)(a)>(t)(b)?(t)(a):(t)(b))
enum expert_placement_state {EXPERT_PLACE_SELECT,EXPERT_PLACE_POST,EXPERT_PLACE_POLL,
 EXPERT_PLACE_COMMIT,EXPERT_PLACE_REFRESH,EXPERT_PLACE_REFRESH_POLL};
'''
owner=r'''
struct object {struct mos_object_id id;void *cpu;u64 va,bytes;};
struct joint_owner {
 struct object frame,expert_pool,expert_stage;int channel;
 u32 expert_slots,placement_phase,policy_moves;int placement_error;
 struct mos_move_op placement_move;struct mos_move_item placement_items[6];
 struct expert_placement_pair placement_pairs[3];struct mos_native_dma placement_copies[6];
 struct mos_policy_move placement_pending;bool placement_has_pending;
 u32 placement_count,placement_batch_max;u64 placement_command_offset;
 struct mos_policy_table policy;struct {const struct {u32 move_limit;} *config;} frequency;
 struct mos_residency residency[12];struct mos_expert_entry entries[6];struct mos_expert_layer layers[3];
 struct mos_expert_backing expert_spare[3];u32 expert_keys[6];u64 expert_offsets[6];
 struct {struct {const struct {u32 experts;} *image;} binding;
  struct {struct mos_group group;} tier;struct mos_expert_set experts;} instance;
 u64 release_offset,copy_release_offset,placement_cpu_ticket,placement_dma_ticket;
 u64 placement_refresh_begin,placement_refresh_ns,placement_plan_ns,placement_dma_begin,placement_dma_ns,placement_commit_ns;
 u64 tier_moves,tier_bytes_in,tier_bytes_out,placement_posts;size_t expert_batch_words;
};
static u64 ticks;static struct joint_owner o;
static struct mos_policy_move plan[5];static u32 cursor,total;
static bool gpu_allowed;static int poll_error,post_busy,post_unknown;static u32 refreshes;
static struct mos_native_dma encoded[6];static u32 encoded_count,executed;
static u64 role_now_ns(void){return ++ticks;}
static void joint_policy_view(struct joint_owner *owner,struct mos_policy_view *v){(void)owner;memset(v,0,sizeof(*v));}
static int choose(struct mos_policy_table *t,const struct mos_policy_view *v,mos_mem_u64 budget,
 struct mos_policy_row *rows,mos_mem_u64 capacity,struct mos_policy_move *out) {
 (void)t;(void)v;(void)budget;(void)rows;(void)capacity;
 if(cursor==total)return 0;*out=plan[cursor++];return 1;
}
static int expert_placement_cpu(void *opaque,mos_u32 first){assert(opaque==&o&&!first&&!o.placement_move.active);refreshes++;return 0;}
static int mos_offload_coordinator_post(int (*task)(void *,mos_u32),void *opaque,u64 *ticket) {
 assert(!task(opaque,0));*ticket=77;return 0;
}
static int mos_offload_coordinator_poll(u64 ticket){assert(ticket==77);return 1;}
int mos_native_dma_batch_pushbuffer(const struct mos_native_dma *copies,size_t count,u32 *commands,size_t cap,size_t *words) {
 assert(count&&count<=6&&cap>=count*11+6);assert(o.placement_move.active);
 memcpy(encoded,copies,count*sizeof(*copies));encoded_count=count;executed=0;
 for(size_t n=0;n<count;n++){assert(copies[n].release==o.frame.va&&copies[n].value==1);assert(copies[n].bytes==48);}
 memset(commands,0,(count*11+6)*4);*words=count*11+6;return 0;
}
int mos_native_post(struct mos_native_channel *channel,u64 push,u32 words,u32 *done,u32 value,u64 *ticket) {
 assert((void *)channel==(void *)&o.channel&&push==o.expert_stage.va+o.placement_command_offset);
 assert(words==encoded_count*11+6&&done==o.frame.cpu&&value==1);
 if(post_busy){post_busy=0;return -EBUSY;}*ticket=99;return post_unknown?-EIO:0;
}
int mos_native_poll(struct mos_native_channel *channel,u64 ticket) {
 assert((void *)channel==(void *)&o.channel&&ticket==99);
 if(poll_error)return poll_error;if(!gpu_allowed)return 0;
 /* Transport fixture executes the ordered DMA list only at its actual final
  * receipt. This is CPU data movement, not authored GPU execution code. */
 if(!executed)for(u32 n=0;n<encoded_count;n++)
  memcpy((void *)(uintptr_t)encoded[n].destination,(void *)(uintptr_t)encoded[n].source,encoded[n].bytes);
 executed=1;return 1;
}
'''
# The real native ABI accepts channel structs; fixture owner carries a byte
# address token only, so adjust its field type to the actual declaration.
owner=owner.replace('int channel;','struct mos_native_channel channel;')
main=r'''
static unsigned char gpu[6][48],ram[6][48],spares[3][48],commands[4096];static u32 release_word;
static struct mos_strata_expert_format format={.blob_bytes=48};
static void fresh(void) {
 memset(&o,0,sizeof(o));cursor=0;total=4;gpu_allowed=false;poll_error=post_busy=post_unknown=0;refreshes=0;ticks=0;
 static const struct mos_policy_hooks hooks={.plan=choose};o.policy.hooks=&hooks;o.policy.move_limit=4;
 o.expert_slots=6;o.frame.cpu=&release_word;o.frame.va=(uintptr_t)&release_word;
 o.expert_stage=(struct object){.cpu=commands,.va=(uintptr_t)commands,.bytes=sizeof(commands)};
 o.placement_command_offset=128;o.expert_pool.va=(uintptr_t)gpu;
 static const struct {u32 experts;} image={4};o.instance.binding.image=(void *)&image;
 static const struct mos_group_image group_image={.rows=3,.members=4};
 o.instance.tier.group=(struct mos_group){.image=&group_image,.table=o.residency,.count=12};
 o.instance.experts=(struct mos_expert_set){.entries=o.entries,.capacity=6,.layer_count=3,.layers=o.layers,.state=MOS_EXPERT_SET_READY};
 for(u32 l=0;l<3;l++) {
  o.layers[l]=(struct mos_expert_layer){.format=&format,.experts=4};
  o.expert_spare[l]=(struct mos_expert_backing){.object={.slot=80+l},.ram=spares[l],.gpu=(uintptr_t)spares[l],.bytes=48};
  for(u32 n=0;n<2;n++) {
   u32 slot=l*2+n;memset(gpu[slot],0x10+slot,48);memset(ram[slot],0xa0+slot,48);
   o.expert_keys[slot]=l*4+n+1;o.expert_offsets[slot]=slot*48;
   o.residency[l*4+n]=(struct mos_residency){.flags=MOS_MEMORY_GPU,.gpu_va=(uintptr_t)gpu[slot],.slot=slot};
   o.residency[l*4+2+n]=(struct mos_residency){.flags=MOS_MEMORY_RAM,.cpu=(uintptr_t)ram[slot],.ram_gpu_va=(uintptr_t)ram[slot],.slot=-1};
   o.entries[slot]=(struct mos_expert_entry){.object={.slot=10+slot},.layer=l,.expert=2+n,
    .ram=ram[slot],.gpu=(uintptr_t)ram[slot],.bytes=48,.state=MOS_EXPERT_ENTRY_READY};
  }
 }
 plan[0]=(struct mos_policy_move){.key=2,.candidate=0,.slot=0};
 plan[1]=(struct mos_policy_move){.key=6,.candidate=2,.slot=2};
 plan[2]=(struct mos_policy_move){.key=3,.candidate=1,.slot=1}; /* repeated layer: next batch */
 plan[3]=(struct mos_policy_move){.key=10,.candidate=4,.slot=4};
}
static void until(u32 phase){for(unsigned n=0;n<20&&o.placement_phase!=phase;n++)assert(!expert_placement_poll(&o));assert(o.placement_phase==phase);}
static void check_fill(const void *p,unsigned value){for(u32 n=0;n<48;n++)assert(((const unsigned char *)p)[n]==value);}
int main(void) {
 assert(!original_expert_set_test());fresh();
 assert(!expert_placement_poll(&o));assert(o.placement_count==2&&o.placement_move.count==4&&o.placement_has_pending);
 assert(o.residency[2].moving&&o.residency[6].moving&&o.residency[0].moving&&o.residency[4].moving);
 post_busy=1;assert(!expert_placement_poll(&o)&&o.placement_phase==EXPERT_PLACE_POST&&!o.placement_dma_ticket);
 assert(!expert_placement_poll(&o)&&o.placement_posts==1&&o.placement_phase==EXPERT_PLACE_POLL);
 assert(!expert_placement_poll(&o)&&o.placement_move.active&&o.expert_keys[0]==1);
 check_fill(gpu[0],0x10);
 gpu_allowed=true;until(EXPERT_PLACE_COMMIT);assert(o.placement_move.active&&o.residency[2].moving);
 assert(!expert_placement_poll(&o));assert(!o.placement_move.active&&o.policy_moves==2);
 check_fill(gpu[0],0xa0);check_fill(gpu[2],0xa2);check_fill(o.entries[0].ram,0x10);check_fill(o.entries[2].ram,0x12);
 assert(o.residency[2].gpu_va==(uintptr_t)gpu[0]&&o.residency[0].cpu==(uintptr_t)spares[0]);
 assert(!expert_placement_poll(&o));assert(o.placement_count==2&&!o.placement_has_pending);
 until(EXPERT_PLACE_COMMIT);assert(!expert_placement_poll(&o));
 check_fill(gpu[1],0xa1);check_fill(gpu[4],0xa4);check_fill(o.entries[1].ram,0x11);check_fill(o.entries[4].ram,0x14);
 assert(o.policy_moves==4&&o.tier_moves==4&&o.placement_posts==2&&o.placement_batch_max==2);
 assert(o.tier_bytes_in==192&&o.tier_bytes_out==192);
 until(EXPERT_PLACE_REFRESH_POLL);assert(expert_placement_poll(&o)==1&&refreshes==1);
 /* A stale policy entry is skipped, never forced. */
 fresh();o.entries[0].state=MOS_EXPERT_ENTRY_EMPTY;assert(!expert_placement_poll(&o));assert(!o.placement_count&&!o.placement_move.active);assert(!expert_placement_poll(&o));assert(o.placement_pairs[0].candidate==2);
 /* One pinned victim prevents the whole Move begin, rolling back every mark. */
 fresh();o.residency[4].readers=1;assert(expert_placement_poll(&o)==-EBUSY&&!o.placement_move.active);
 for(u32 n=0;n<12;n++)assert(!o.residency[n].moving);
 /* Unknown post ownership retains exact ticket/commands/all moving entries;
  * subsequent poll never clears it or publishes partially completed data. */
 fresh();assert(!expert_placement_poll(&o));post_unknown=1;assert(expert_placement_poll(&o)==-EIO);
 assert(o.placement_phase==EXPERT_PLACE_POLL&&o.placement_dma_ticket==99&&o.placement_move.active);
 poll_error=-EIO;assert(expert_placement_poll(&o)==-EIO&&o.placement_dma_ticket==99&&o.expert_keys[0]==1);
 assert(o.residency[2].moving&&o.residency[6].moving);
 return 0;
}
'''
with tempfile.TemporaryDirectory() as temporary:
 path=Path(temporary);(path/'test.c').write_text(prefix+pair+owner+function('expert_placement_poll')+main)
 subprocess.run(['cc','-std=gnu11','-O1','-g','-Werror','-fsanitize=address,undefined','-I',str(ROOT),str(path/'test.c'),placement_object(temporary),'-o',str(path/'test')],check=True)
 subprocess.run([str(path/'test')],check=True)
print('PASS actual placement batch + Move + Expert exchange: policy order, repeated-layer boundary, bytes, pending and unknown fences')
