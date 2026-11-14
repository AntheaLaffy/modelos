#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Actual PLE state machine + actual prefill wait/join/drain, controlled CPU/GPU fences."""
from pathlib import Path
import subprocess,tempfile
ROOT=Path(__file__).resolve().parents[2]
s=(ROOT/'serve/offload/prefill.c').read_text()
model=(ROOT/'serve/offload/model.c').read_text()
def function(name,s=s):
 start=s.index('static int '+name+'(');opening=s.index('{',start);depth=1;end=opening+1
 while depth:
  depth+=(s[end]=='{')-(s[end]=='}');end+=1
 return s[start:end]+'\n'
prefix=r'''
#define main original_ple_tests
#include "tests/ple-input.c"
#undef main
#include <errno.h>
typedef uint8_t u8;typedef uint16_t u16;typedef uint32_t u32;typedef uint64_t u64;
#define PF_WAIT_NS 20000000000ULL
#define PF_SEM_H 52
#define READ_ONCE(x) (x)
#include "models/flash/prompt.h"
#include "serve/offload/prefill-ple.h"
#include "serve/offload/expert-input.h"
struct prefill_path {
 int inputs;
 struct mos_flash_prompt_source source;
 struct prefill_ple_job ple_job;
 struct mos_expert_input disk_input;u64 disk_ticket;bool disk_cc;u64 ple_finished_at,ple_wait_ns,ple_ns;u32 ple_gpu_polls;
 struct {void *cpu;} host,push;u64 ple,ticket,cticket,upload_ticket;
};
struct mos_strata_instance_binding {
 const struct mos_source_object *ple_source;const unsigned char *ple_buffer;u64 ple_buffer_physical;
};
static int mos_inputs_end(int *inputs,u32 fenced){assert(fenced==1);*inputs=0;return 0;}
static int mos_expert_input_poll_unused(struct mos_expert_input *i) {assert(!i);return -117;}
#define mos_expert_input_poll mos_expert_input_poll_unused
static int mos_expert_input_retire_unused(struct mos_expert_input *i) {assert(!i);return -16;}
#define mos_expert_input_retire mos_expert_input_retire_unused
struct fixture_ce {int channel;};
struct joint_owner {struct prefill_path prefill;struct {struct mos_strata_instance_binding binding;} instance;int channel;struct fixture_ce copy_transfer,upload_transfer;};
static int *mos_ce_transfer_channel(struct fixture_ce *t){return &t->channel;}
static const struct mos_prefill_geometry geometry={.n=2560};
static u64 clock_ns;static unsigned gpu_pending,gpu_polls;static int gpu_error,submit_error;
static u64 role_now_ns(void){return clock_ns+=10;}
static void role_pause(void){clock_ns+=10;}
static unsigned queries,address_waits,release_expected;static int release_error;
static unsigned release_word;
static int mos_native_release_word(const int *channel,unsigned **word,unsigned *value) {
 (void)channel;queries++;if(release_error)return 0;
 *word=&release_word;*value=release_expected;return 1;
}
static int mos_role_wait_word(volatile const u32 *word,u32 expected,u32 cycles) {
 assert(word==&release_word&&expected==release_expected&&cycles==4096);
 assert(*word==~expected);address_waits++;clock_ns+=10;return 0;
}
static int mos_native_poll(int *channel,u64 id) {
 (void)channel;assert(id);gpu_polls++;
 if(gpu_pending){gpu_pending--;return 0;}return gpu_error?gpu_error:1;
}
'''
submit=r'''
static int prefill_submit(struct joint_owner *o) {
 /* First hash is posted before real GPU submission; no input bytes are
  * consumed by this independent first-layer route in the fixture. */
 assert(ticket||o->prefill.ple_job.result);
 if(submit_error)return submit_error;
 return prefill_wait(o,1,PF_WAIT_NS);
}
'''
main=r'''
static float output[512*2560+1];
static struct mos_source_object table={.bytes=128*90,.logical=LOGICAL,.shape={160,128,0,0},.dtype=20,.kind=1};
static struct joint_owner owner;
static int owned_tokens[512],owned_history[4][2];static u32 owned_counts[4];
static void fresh(void) {
 reset();memset(&owner,0,sizeof(owner));owner.prefill.host.cpu=output;
 owner.prefill.source.weights.geometry=&geometry;
 owner.prefill.ple_job.tokens=owned_tokens;owner.prefill.ple_job.capacity=512;
 owner.prefill.ple_job.history=owned_history;owner.prefill.ple_job.counts=owned_counts;owner.prefill.ple_job.sequence_capacity=4;
 owner.instance.binding=(struct mos_strata_instance_binding){&table,buffer,(uintptr_t)buffer};
 gpu_pending=gpu_polls=0;gpu_error=submit_error=0;clock_ns=0;allow=true;
 queries=address_waits=release_error=0;release_expected=7;release_word=~release_expected;
 output[512*2560]=42;
}
int main(void) {
 assert(!original_ple_tests());fresh();
 int tokens[12];for(unsigned i=0;i<12;i++)tokens[i]=100+i;
 u32 counts[2]={9,3};int histories[2][2]={{1,2},{30,40}};
 /* GPU remains pending while all 3 batches run, each sequence with private
  * snapshotted history, one physical row window, original token order. */
 gpu_pending=30;
 assert(!prefill_submit_ple(&owner,tokens,counts,histories,2));
 assert(address_waits==30&&queries==30);
 assert(gpu_polls==31&&hash_calls==3&&decodes==12*16&&!ticket&&!rows_active);
 assert(histories[0][0]==107&&histories[0][1]==108);
 assert(histories[1][0]==110&&histories[1][1]==111);
 assert(owner.prefill.ple_gpu_polls>0&&owner.prefill.ple_gpu_polls<gpu_polls&&!owner.prefill.ple_job.active);
 assert(owner.prefill.ple_finished_at<clock_ns&&output[512*2560]==42);
 for(unsigned r=0;r<12*16;r++) {
  unsigned local=r<128?r:r<144?r-128:r-144;
  assert(output[r*160]==(float)((127-local)*1000));
 }
 /* GPU finishes before PLE: actual join finishes before Expert caller can
  * proceed, histories commit exactly once, no CPU/disk ticket survives. */
 fresh();gpu_pending=1;
 assert(!prefill_submit_ple(&owner,tokens,counts,histories,2));
 assert(gpu_polls==2&&owner.prefill.ple_wait_ns>10&&!ticket&&!rows_active);
 assert(owner.prefill.ple_job.at==12);
 /* The admitted snapshots survive caller mutation, including later tokens
  * outside the first batch and independent per-sequence histories. */
 fresh();int saved[12];memcpy(saved,tokens,sizeof(saved));
 assert(!prefill_ple_job_start(&owner.prefill.ple_job,&table,tokens,counts,
  (const int (*)[2])histories,2,buffer,(uintptr_t)buffer,output,sizeof(output)));
 tokens[8]=-999;histories[0][1]=-999;
 assert(prefill_ple_job_start(&owner.prefill.ple_job,&table,tokens,counts,
  (const int (*)[2])histories,2,buffer,(uintptr_t)buffer,output,sizeof(output))==-16);
 while(!prefill_ple_progress(&owner.prefill)){}
 assert(owner.prefill.ple_job.history[0][1]==saved[8]&&histories[0][1]==-999);
 memcpy(tokens,saved,sizeof(tokens));
 /* Failed GPU publication still retires the posted PLE work, but leaves
  * caller histories uncommitted. No worker points into the caller stack. */
 fresh();submit_error=-5;int before[2][2];memcpy(before,histories,sizeof(before));
 assert(prefill_submit_ple(&owner,tokens,counts,histories,2)==-5);
 assert(!owner.prefill.ple_job.active&&!ticket&&!rows_active);
 assert(!memcmp(before,histories,sizeof(before))&&prefill_drain(&owner)==1);
 /* A fenced row failure can retire; a lost CPU or disk receipt cannot. */
 fresh();disk_error=1;
 assert(prefill_submit_ple(&owner,tokens,counts,histories,2)==-5);
 assert(!owner.prefill.ple_job.active&&!ticket&&!rows_active);
 assert(!memcmp(before,histories,sizeof(before))&&prefill_drain(&owner)==1);
 for(unsigned lost=0;lost<2;lost++) {
  fresh();owner.prefill.inputs=1;if(lost)rows_unknown=1;else poll_unknown=1;
  assert(prefill_submit_ple(&owner,tokens,counts,histories,2)==-117);
  assert(owner.prefill.ple_job.active&&prefill_drain(&owner)==-117&&owner.prefill.inputs==1);
  assert(!memcmp(before,histories,sizeof(before)));
  assert(prefill_ple_job_start(&owner.prefill.ple_job,&table,tokens,counts,
   (const int (*)[2])histories,2,buffer,(uintptr_t)buffer,output,sizeof(output))==-16);
 }
 /* Actual admission bounds are existing chunk/sequence/output capacities. */
 fresh();u32 invalid[2]={512,1};
 assert(prefill_ple_job_start(&owner.prefill.ple_job,&table,tokens,invalid,
  (const int (*)[2])histories,2,buffer,(uintptr_t)buffer,output,sizeof(output))==-22);
 assert(prefill_ple_job_start(&owner.prefill.ple_job,&table,tokens,counts,
  (const int (*)[2])histories,2,buffer,(uintptr_t)buffer,output,12*10240-1)==-22);
 assert(!owner.prefill.ple_job.active&&output[512*2560]==42);
 owner.prefill.ple_job.capacity=11;
 assert(prefill_ple_job_start(&owner.prefill.ple_job,&table,tokens,counts,
  (const int (*)[2])histories,2,buffer,(uintptr_t)buffer,output,sizeof(output))==-22);
 assert(owner.prefill.ple_job.tokens==owned_tokens&&!owner.prefill.ple_job.active);

 /* The shared native owner wait also uses the exact channel value,
  * including zero, and never treats a missing release as safe completion. */
 fresh();gpu_pending=2;release_expected=0;release_word=~release_expected;
 assert(!joint_native_wait(&owner,1,PF_WAIT_NS)&&address_waits==2&&queries==2);
 fresh();gpu_pending=2;release_error=1;
 assert(joint_native_wait(&owner,1,PF_WAIT_NS)==-EUCLEAN&&!address_waits);
 fresh();gpu_pending=100;
 assert(joint_native_wait(&owner,1,25)==-ETIMEDOUT&&gpu_pending&&address_waits);
 return 0;
}
'''
source=prefix+function('joint_native_wait',model)+function('prefill_ple_progress')+function('prefill_wait')+submit+function('prefill_submit_ple')+function('prefill_drain')+main
with tempfile.TemporaryDirectory() as temporary:
 path=Path(temporary);(path/'test.c').write_text(source)
 subprocess.run(['cc','-std=gnu11','-O1','-g','-Werror','-fsanitize=address,undefined','-I',str(ROOT),str(path/'test.c'),'-o',str(path/'test')],check=True)
 subprocess.run([str(path/'test')],check=True)
print('PASS actual PLE + first-route GPU wait/join/drain; snapshots, grouped histories and failed/unknown fences')
