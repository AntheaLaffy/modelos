#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Actual typed disk input + bounded prompt staging and exact-ticket retirement."""
from pathlib import Path
import subprocess,tempfile
ROOT=Path(__file__).resolve().parents[2]
prefill=(ROOT/'serve/offload/prefill.c').read_text();model=(ROOT/'serve/offload/model.c').read_text()
def function(source,name,kind='int'):
 start=source.index('static '+kind+' '+name+'(');opening=source.index('{',start);depth=1;end=opening+1
 while depth:
  depth+=(source[end]=='{')-(source[end]=='}');end+=1
 return source[start:end]+'\n'
prefix=r'''
#include <stdint.h>
typedef uint8_t u8;typedef uint32_t u32;typedef uint64_t u64;
#include <stdbool.h>
#include <assert.h>
#include <string.h>
#include "serve/offload/expert-set.h"
static mos_u64 role_pa(const void *address){return (uintptr_t)address;}
#include "serve/offload/catalog.c"
#include "serve/offload/expert-input.c"
static unsigned char disk[96];static bool reserved,active;static int disk_error,post_error;
static mos_u64 source,target;
int mos_offload_image_reserve_into(mos_u32 slot,mos_u64 logical,mos_u64 destination,mos_u64 bytes) {
 assert(slot==MOS_OFFLOAD_IMAGE_SCRATCH_SLOT&&bytes==16);if(reserved)return -16;
 assert(logical>>48==MOS_OFFLOAD_SOURCE_PACK);logical-=MOS_OFFLOAD_SOURCE(MOS_OFFLOAD_SOURCE_PACK);
 assert(logical<=sizeof(disk)-bytes);source=logical;target=destination;reserved=true;return 0;
}
int mos_offload_image_post(mos_u32 slot) {
 assert(slot==MOS_OFFLOAD_IMAGE_SCRATCH_SLOT&&reserved&&!active);if(post_error)return post_error;
 active=true;return 0;
}
int mos_offload_image_poll(void) {
 assert(active);active=reserved=false;if(disk_error)return -5;
 memcpy((void *)(uintptr_t)target,disk+source,16);return 1;
}
static void expected(const void *ram,unsigned model,unsigned expert) {
 assert(!model);for(unsigned r=0;r<3;r++)assert(!memcmp((const char *)ram+r*16,disk+r*32+expert*16,16));
}
#include <errno.h>
#include "serve/gpu-native/native.h"
#include "serve/offload/prefill-share.h"
#define PF_WAIT_NS 100ULL
#define PF_SEM_G0 256
#define PF_SEM_G1 272
#define PF_SEM_H 52
#define READ_ONCE(x) (x)
#define ARRAY_SIZE(a) (sizeof(a)/sizeof((a)[0]))
#define ALIGN(n,a) (((n)+(a)-1)&~((a)-1))
struct joint_object {struct mos_object_id id;u64 va,bytes,lease,map;void *cpu;};
struct prefill_path {
 int inputs;bool walk_closed;
 struct mos_expert_input disk_input;u64 disk_ticket,disk_input_bytes,disk_experts,disk_wait_ns,copy_bytes,copy_count;
 u64 share_gpu_first_ns,ticket,cticket,upload_ticket;u32 ring_epoch,disk_groups;bool disk_cc,use_cc,share_gpu_pending;
 struct joint_object push;struct {bool active;} ple_job;
};
struct fixture_ce {struct mos_native_channel channel;u64 lease;bool initialized;};
static struct mos_native_channel *mos_ce_transfer_channel(struct fixture_ce *t){return &t->channel;}
struct joint_owner {
 struct prefill_path prefill;struct mos_expert_layer layers[3];
 struct joint_object expert_stage,frame;u64 expert_stride,placement_command_offset,expert_command_offset,release_offset,copy_release_offset;
 struct mos_expert_backing expert_spare[3];u32 expert_slots,expert_keys[3],expert_layers[3];u64 expert_offsets[3];
 struct {u64 va;} expert_pool;struct mos_native_dma placement_copies[96];
 struct mos_native_channel channel;struct fixture_ce copy_transfer,upload_transfer;u64 channel_lease,context_epoch;bool context_current,context_bound;
};
static struct joint_owner owner;static struct mos_native_dma submitted;
static unsigned char stage_ram[32768] __attribute__((aligned(4096))),ring[16][48];static u64 sem[64];
static u64 now;static int gpu_error,unknown_post;static bool gpu_hold,gpu_copied;static unsigned release_calls;
static u64 role_now_ns(void){return ++now;}
static unsigned address_waits;
static void role_pause(void){now++;}
int mos_native_release_word(const struct mos_native_channel *c,unsigned **word,unsigned *value) {
 assert(c==(owner.prefill.disk_cc?&owner.copy_transfer.channel:&owner.channel));
 *word=(u32 *)sem;*value=1;return 1;
}
int mos_role_wait_word(volatile const u32 *word,u32 expected,u32 cycles) {
 assert(word==(u32 *)sem&&expected==1&&cycles==4096);address_waits++;now+=2;return 0;
}
static int mos_inputs_end(int *inputs,u32 fenced){assert(fenced==1);*inputs=0;return 0;}
static int prefill_ple_progress(struct prefill_path *p){assert(!p->ple_job.active);return 1;}
int mos_role_ram_alloc(u32 owner,u64 bytes,u64 alignment,struct mos_object_id *out) {
 (void)owner;assert(bytes<=sizeof(stage_ram)&&alignment==4096);*out=(struct mos_object_id){.slot=5};return 0;
}
static void *mos_owner_ram_address(struct mos_object_id id,u64 bytes){assert(id.slot==5&&bytes<=sizeof(stage_ram));return stage_ram;}
int mos_role_gpu_va_acquire(u64 bytes,u64 alignment,u64 *lease,u64 *va){assert(bytes<=sizeof(stage_ram)&&alignment==4096);*lease=1;*va=(uintptr_t)stage_ram;return 0;}
int mos_role_gpu_map(struct mos_object_id id,u64 va,u64 *map){assert(id.slot==5&&va==(uintptr_t)stage_ram);*map=1;return 0;}
int mos_native_dma_pushbuffer(const struct mos_native_dma *copy,u32 *commands) {
 submitted=*copy;gpu_copied=false;assert(copy->source==(uintptr_t)stage_ram&&copy->bytes==48);
 assert(commands==(u32 *)(stage_ram+owner.placement_command_offset));memset(commands,0,17*4);return 0;
}
int mos_native_post(struct mos_native_channel *channel,u64 push,u32 words,u32 *done,u32 value,u64 *ticket) {
 assert(channel==(owner.prefill.use_cc?&owner.copy_transfer.channel:&owner.channel));
 assert(push==(uintptr_t)stage_ram+owner.placement_command_offset&&words==17&&done==(u32 *)sem&&value==1);
 *ticket=88;return unknown_post?-EIO:0;
}
int mos_native_poll(struct mos_native_channel *channel,u64 ticket) {
 assert(ticket==88&&channel==(owner.prefill.disk_cc?&owner.copy_transfer.channel:&owner.channel));
 if(gpu_error)return gpu_error;if(gpu_hold)return 0;
 if(!gpu_copied){memcpy((void *)(uintptr_t)submitted.destination,(const void *)(uintptr_t)submitted.source,submitted.bytes);gpu_copied=true;}
 return 1;
}
u32 mos_native_put(const struct mos_native_channel *c){(void)c;return 1;}
static int m3_native_channel_release(u64 lease,u32 put){assert(lease&&put==1);release_calls++;return 0;}
static u64 m3_gpu_context_epoch_on(u32 index){assert(!index);return 9;}
static int mos_ce_transfer_release(struct fixture_ce *t) {
 if(!t->lease)return 0;
 int rc=m3_native_channel_release(t->lease,mos_native_put(&t->channel));
 if(!rc){t->lease=0;t->initialized=false;}return rc;
}
static int prefill_submit(struct joint_owner *o) {
 assert(!o->prefill.share_gpu_pending);o->prefill.ticket=o->prefill.cticket=0;
 sem[(PF_SEM_G0+8)/8]=55;return 0;
}
static int prefill_run_start(struct joint_owner *o) {
 assert(!o->prefill.ticket&&!o->prefill.cticket&&!o->prefill.disk_ticket);
 memset((u8 *)sem+PF_SEM_G0,0,32);o->prefill.share_gpu_pending=false;o->prefill.ring_epoch=0;return 0;
}
'''
main=r'''
static struct mos_strata_expert_format format={.n_embd=2,.n_ff=2,.gu_row=8,.down_row=8,.up_offset=16,.down_offset=32,.blob_bytes=48};
static struct mos_source_object tensors[3];
static void fresh(void) {
 memset(&owner,0,sizeof(owner));memset(stage_ram,0,sizeof(stage_ram));memset(ring,0xee,sizeof(ring));memset(sem,0,sizeof(sem));
 reserved=active=false;disk_error=post_error=0;now=0;gpu_error=unknown_post=0;gpu_hold=false;release_calls=address_waits=0;
 for(unsigned r=0;r<3;r++) {
  tensors[r]=(struct mos_source_object){.logical=r*32,.bytes=32,.shape={2,2,2},.kind=1};
  owner.layers[0].tensors[r]=tensors+r;
 }
 for(unsigned l=0;l<3;l++)owner.layers[l].format=&format;
 owner.prefill.push.cpu=sem;owner.prefill.use_cc=true;owner.frame.cpu=sem;owner.frame.va=(uintptr_t)sem;
 owner.expert_stride=4096;owner.copy_transfer.lease=2;owner.copy_transfer.initialized=true;owner.channel_lease=1;
 /* Actual zero-VRAM-cache stage path: one max-Expert prefix plus command
  * capacity, without allocating a spare for each absent cache layer. */
 assert(!expert_stage_start(&owner));assert(owner.expert_command_offset==4096);
 assert(owner.placement_command_offset==4096&&owner.expert_stage.bytes==12288);
 for(unsigned l=0;l<3;l++)assert(!owner.expert_spare[l].ram);
}
int main(void) {
 for(unsigned n=0;n<sizeof(disk);n++)disk[n]=n+1;fresh();
 /* More disk Experts than the zero-entry RAM cache can admit: repeated
  * bounded typed reads still fill distinct real group ring positions. */
 for(unsigned n=0;n<16;n++) {
  unsigned expert=n%2;
  assert(!prefill_disk_copy(&owner,0,expert,(uintptr_t)ring[n]));
  expected(ring[n],0,expert);
  assert(!owner.prefill.disk_ticket&&owner.prefill.disk_input.state==MOS_EXPERT_EMPTY);
 }
 assert(owner.prefill.disk_experts==16&&owner.prefill.disk_input_bytes==16*48&&owner.prefill.copy_bytes==16*48);
 /* Compute-channel fallback has the same bounded ownership. */
 fresh();owner.prefill.use_cc=false;
 assert(!prefill_disk_copy(&owner,0,1,(uintptr_t)ring[0]));expected(ring[0],0,1);
 /* A pending/unknown copy keeps the prefix, ring and exact selected channel.
  * Reentry cannot overwrite the prefix; a lease is not returned early. */
 fresh();gpu_hold=true;owner.prefill.inputs=1;
 assert(prefill_disk_copy(&owner,0,1,(uintptr_t)ring[0])==-ETIMEDOUT);
 assert(address_waits);
 assert(owner.prefill.disk_ticket==88&&joint_copy_put(&owner)==-EBUSY&&!release_calls&&owner.prefill.use_cc);
 unsigned char saved[48];memcpy(saved,stage_ram,48);
 assert(prefill_disk_copy(&owner,0,0,(uintptr_t)ring[1])==-EBUSY&&!memcmp(saved,stage_ram,48));
 assert(prefill_drain(&owner)==0&&owner.prefill.inputs==1);
 gpu_hold=false;assert(prefill_drain(&owner)==1&&!owner.prefill.disk_ticket&&!owner.prefill.inputs);expected(ring[0],0,1);
 assert(!joint_copy_put(&owner)&&release_calls==1);
 fresh();owner.prefill.use_cc=false;unknown_post=1;
 assert(prefill_disk_copy(&owner,0,1,(uintptr_t)ring[0])==-EIO);
 assert(owner.prefill.disk_ticket==88&&joint_channel_put(&owner)==-EBUSY&&!release_calls);
 gpu_error=-EIO;assert(prefill_drain(&owner)==-EIO&&owner.prefill.disk_ticket==88);
 gpu_error=0;assert(prefill_drain(&owner)==1);assert(!joint_channel_put(&owner)&&release_calls==1);
 /* Uncertain disk publication cannot retire/reuse staging or its source. */
 fresh();post_error=-5;
 assert(prefill_disk_copy(&owner,0,1,(uintptr_t)ring[0])==-117);
 assert(owner.prefill.disk_input.state==MOS_EXPERT_QUARANTINED&&prefill_drain(&owner)==-117);
 assert(prefill_disk_copy(&owner,0,0,(uintptr_t)ring[1])==-EBUSY);
 /* Split-run accounting retains the actual first completion time in scalar
  * owner metadata, never fabricates a new semaphore completion. */
 fresh();owner.prefill.inputs=1;owner.prefill.share_gpu_pending=true;owner.prefill.ticket=owner.prefill.cticket=1;
 assert(!prefill_disk_flush(&owner,5));assert(owner.prefill.share_gpu_pending&&owner.prefill.share_gpu_first_ns==55);
 assert(!sem[(PF_SEM_G0+8)/8]&&owner.prefill.ring_epoch==5);
 assert(prefill_ring_reuse_wait(5,5)==0&&prefill_ring_reuse_wait(6,5)==0&&prefill_ring_reuse_wait(7,5)==6);
 assert(!prefill_disk_flush(&owner,8)&&owner.prefill.share_gpu_first_ns==55&&owner.prefill.disk_groups==2&&owner.prefill.inputs==1);
 return 0;
}
'''
source=prefix+function(model,'expert_copy_stride','u64')+function(model,'expert_stage_start')+function(prefill,'prefill_disk_flush')+function(prefill,'prefill_disk_copy')+function(prefill,'prefill_drain')+function(model,'joint_copy_put')+function(model,'joint_channel_put')+main
with tempfile.TemporaryDirectory() as temporary:
 path=Path(temporary);(path/'test.c').write_text(source)
 subprocess.run(['cc','-std=gnu11','-O1','-g','-Werror','-fsanitize=address,undefined','-I',str(ROOT),str(path/'test.c'),'-o',str(path/'test')],check=True)
 subprocess.run([str(path/'test')],check=True)
print('PASS actual typed NVMe inputs + bounded staging, zero-entry cache, ring epochs and exact disk/CE ownership')
