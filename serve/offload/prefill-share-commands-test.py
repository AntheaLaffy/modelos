#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compile actual CPU join/Expert segment functions against CPU transport fixtures."""
from pathlib import Path
from tests.rust_runtime import native_library, os_library
import subprocess
import tempfile
ROOT=Path(__file__).resolve().parents[2]
s=(ROOT/'serve/offload/prefill.c').read_text()
def function(name,kind='int'):
 pattern='static '+kind+' '+name+'(';start=s.index(pattern)
 while s.index(';',start)<s.index('{',start):start=s.index(pattern,start+1)
 opening=s.index('{',start);depth=1;end=opening+1
 while depth:
  depth+=(s[end]=='{')-(s[end]=='}');end+=1
 return s[start:end]+'\n'
prefix=r'''
#include <assert.h>
#include <errno.h>
#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <string.h>
typedef uint8_t u8;typedef uint16_t u16;typedef uint32_t u32;typedef uint64_t u64;
#include "serve/gpu-native/native.h"
#include "models/flash/prompt.h"
#include "models/flash/decision.h"
#include "serve/offload/prefill-share.h"
#include "serve/offload/expert-input.h"
#include "serve/offload/prefill-resident.h"
#define PF_PUSH 4096
#define PF_PUBLISH_WORDS 28
#define PF_LIST_PUSH 64
#define PF_SEM_D 0
#define PF_SEM_C 16
#define PF_SEM_X 48
#define PF_SEM_Y 56
#define PF_SEM_H 52
#define PF_SEM_WALL 288
#define PF_SEM_LIST 32
#define PF_SEM_G0 256
#define PF_SEM_START 352
#define PF_SEM_RING 368
#define PF_SEM_END 384
#define WRITE_ONCE(x,v) ((x)=(v))
#define READ_ONCE(x) (x)
struct buffer {void *cpu;u64 va,bytes;};
struct prefill_path {
 struct mos_flash_prompt_source source;
 struct buffer push,cpush,hout,stage,list,host,group_tables;u32 table_bytes;u64 table_dma_bytes;struct mos_native_program_list run;
 u32 push_words,cwords,copies,c_value,d_value,cpu_seq,use_cc,ring_wait,ring_wait_count,pipelined_batches;
 struct mos_native_dma copy[32];u64 copy_bytes,copy_count,segments;
 u32 cache_full_roots,cache_reused_roots,resident_chain_groups;
 u32 qmd_time_marks,ce_time_marks;
 struct {bool active;} ple_job;
 struct mos_expert_input disk_input;u64 disk_ticket;bool disk_cc;u32 ring_epoch;
 u32 share_wall_route,share_wall_set,d2h,d2h_rows;bool counts_readback,choice_readback;u64 choice_host;struct mos_flash_choice_layout choice;struct mos_flash_rows_layout rows;u64 order,bounds;u64 cnt;u64 ticket,cticket,upload_ticket;
 int inputs;
 u32 share_gpu_pending;
 u64 gpu_last_ns,runs;
 struct buffer hmix;struct {u64 mixed,gu;} buf;
};
static int mos_inputs_end(int *inputs,u32 fenced){assert(fenced==1);*inputs=0;return 0;}
static int mos_expert_input_poll_unused(struct mos_expert_input *i) {assert(!i);return -117;}
#define mos_expert_input_poll mos_expert_input_poll_unused
static int mos_expert_input_retire_unused(struct mos_expert_input *i) {assert(!i);return -16;}
#define mos_expert_input_retire mos_expert_input_retire_unused
struct fixture_ce {struct mos_native_channel channel;u64 lease;};
struct joint_owner {struct prefill_path prefill;struct mos_native_channel channel;struct fixture_ce copy_transfer,upload_transfer;};
static struct mos_native_channel *mos_ce_transfer_channel(struct fixture_ce *t){return &t->channel;}
static const struct mos_prefill_geometry geometry={.n=2048,.experts=512};
static int prefill_ple_progress(struct prefill_path *p) {assert(!p->ple_job.active);return 1;}
static u32 *posted_done;static u32 posted_value;
static u32 *copy_done;static u32 copy_value,expert_pipelines,ordered_publish;
static int compute_poll=1,copy_poll=1,upload_poll=1,fail_compute;
static unsigned histogram_copies,activation_copies,choice_copies,row_copies,readback_batches;
static u32 *upload_done;static u32 upload_value;
static int joint_context_registers(struct joint_owner *o,u32 *words,u32 cap) {
 (void)o;(void)words;(void)cap;return 0;
}
int mos_native_poll(struct mos_native_channel *channel,u64 ticket) {
 assert(ticket);return channel->aliases.token==77?copy_poll:channel->aliases.token==88?upload_poll:compute_poll;
}
int mos_native_post(struct mos_native_channel *channel,u64 push,u32 words,u32 *done,u32 value,u64 *ticket) {
 (void)push;(void)words;
 if(channel->aliases.token!=77&&channel->aliases.token!=88&&fail_compute){*ticket=0;return -EIO;}
 *ticket=1;posted_done=done;posted_value=value;
 if(channel->aliases.token==77){copy_done=done;copy_value=value;}
 if(channel->aliases.token==88){upload_done=done;upload_value=value;}return 0;
}
int mos_native_dma_pushbuffer(const struct mos_native_dma *c,u32 *out) {
 assert(c->source==0x90000 && c->destination==0xa0000 && c->release==0x10000+PF_SEM_LIST && c->bytes==4096 && c->value==1);
 for(u32 i=0;i<17;i++)out[i]=0xfeed0000+i;return 0;
}
int mos_native_pushbuffer(u64 root,u32 out[8]) {memset(out,0,32);out[2]=0x20012087;out[3]=0x1011;out[5]=(u32)(root>>8);return 0;}
int mos_native_acquire_pushbuffer(u64 address,u32 value,u32 out[6]) {
 out[0]=0x20050017;out[1]=(u32)address;out[2]=(u32)(address>>32);out[3]=value;out[4]=out[5]=0;return 0;
}
int mos_native_dma_batch_pushbuffer(const struct mos_native_dma *c,size_t n,u32 *out,size_t cap,size_t *words) {
 assert(n>=1&&n<=5);assert(cap>=17);
 if(n==2 && c[0].source==0x90000){ordered_publish++;
  assert(cap>=28 && c[0].destination==0xa0000 && c[0].release==0x10000+PF_SEM_LIST && c[0].bytes==4096 && c[0].value==1);
  assert(c[1].source==0xc0000 && c[1].destination==0xb0000 && c[1].bytes==8192);
  assert(c[1].release==c[0].release && c[1].value==1);
  for(u32 i=0;i<28;i++)out[i]=0xfeed0000+i;*words=28;return 0;
 }
 if(c[0].release==0x10000+PF_SEM_H) {
  readback_batches++;
  for(size_t i=0;i<n;i++) {
   assert(c[i].release==c[0].release&&c[i].value==1);
   if(c[i].source==0xb0000+0x100){
    assert(c[i].destination==0xc0000+0x100&&c[i].bytes==512*4);histogram_copies++;
   } else if(c[i].source==0xf1000) {assert(c[i].destination==0xc0800&&c[i].bytes==515*4);row_copies++;
   } else if(c[i].source==0xb0200) {assert(c[i].destination==0xc0200&&c[i].bytes==513*4);row_copies++;
} else if(c[i].source==0xf0000) {assert(c[i].destination==0xc0400&&c[i].bytes==513*4);choice_copies++;
   } else {
    assert(c[i].source==0xd0000&&c[i].destination==0xe0000&&c[i].bytes==2*2048*4);activation_copies++;
   }
  }
 } else if(n==1)assert(c[0].source==0x20000 && c[0].destination==0x30000 && c[0].release==0x10000+PF_SEM_Y && c[0].value==42);
 else assert(c[0].release==0x10000+PF_SEM_C && c[0].value==c[1].value && c[0].value>0);
 for(u32 i=0;i<17;i++)out[i]=0xc0ff0000+i;*words=17;return 0;
}
int mos_native_dma_batch_pipelined_pushbuffer(const struct mos_native_dma *c,size_t n,u32 *out,size_t cap,size_t *words) {
 assert(n==2&&c[0].release==0x10000+PF_SEM_C);expert_pipelines++;
 for(size_t i=0;i<n;i++)for(size_t j=i+1;j<n;j++){
  assert(c[i].destination+c[i].bytes<=c[j].destination || c[j].destination+c[j].bytes<=c[i].destination);
 }
 return mos_native_dma_batch_pushbuffer(c,n,out,cap,words);
}
'''
main=r'''
int main(void) {
 u32 push[2048]={0},cpush[1024]={0};struct joint_owner owner={0};struct prefill_path *p=&owner.prefill;
 p->source.weights.geometry=&geometry;
 p->push=(struct buffer){push,0x10000,sizeof(push)};p->cpush=(struct buffer){cpush,0x40000,sizeof(cpush)};
 p->use_cc=1;assert(!prefill_run_start(&owner));
 u32 *first=push+PF_PUSH/4;
 assert(p->cwords==28 && p->push_words==6 && first[0]==0x20050017);
 assert(first[1]==0x10000+PF_SEM_LIST && first[3]==1 && first[5]==4099);
 
 p->runs=1;
 p->push_words=0;
 p->hout.va=0x20000;p->cpu_seq=41;p->cwords=7;
 assert(!prefill_cpu_join(&owner,0x30000,4096));
 u32 *w=push+PF_PUSH/4;
 assert(p->push_words==29 && p->cpu_seq==42 && p->cwords==7);
 assert(w[0]==0x20050017 && w[1]==0x10000+PF_SEM_X && w[3]==42 && w[5]==4099);
 assert(w[6]==0xc0ff0000 && w[22]==0xc0ff0010);
 assert(w[23]==0x20050017 && w[24]==0x10000+PF_SEM_Y && w[26]==42 && w[28]==4099);
 p->push_words=0;p->cwords=28;p->copies=2;p->use_cc=1;p->d_value=2;p->ring_wait=1;
 p->run.count=1;p->run.root=0x60000;
 p->copy[0]=(struct mos_native_dma){0x70000,0x80000,0x10000+PF_SEM_C,4096,0};p->copy[1]=p->copy[0];p->copy[1].source=0x71000;p->copy[1].destination=0x82000;
 assert(!prefill_segment(&owner));
 assert(w[15]==0x10 && p->cache_reused_roots==1 && !p->cache_full_roots);
 assert(p->cwords==51 && cpush[28]==0x20050017 && cpush[29]==0x10000+PF_SEM_RING);
 assert(cpush[31]==1 && cpush[33]==4099 && cpush[34]==0xc0ff0000);
 assert(p->ring_wait_count==1 && !p->ring_wait && p->pipelined_batches==1 && expert_pipelines==1);
 for(u32 i=0;i<p->cwords;i++)if(cpush[i]==0x20050017)assert(cpush[i+1]!=0x10000+PF_SEM_X);
 /* First two ring halves can be copied without waiting on product-chain D.
  * A gather release counts every group, including resident-only prefixes. */
 for(u32 q=0;q<5;q++){
  p->cwords=28;p->push_words=0;p->copies=2;p->run.count=1;p->run.last=NULL;
  p->ring_wait=q<2?0:q-1;u32 waits=p->ring_wait_count;
  assert(!prefill_segment(&owner));
  assert(p->cwords==(q<2?45:51));
  if(q>=2)assert(cpush[29]==0x10000+PF_SEM_RING && cpush[31]==q-1);
  assert(p->ring_wait_count==waits+(q>=2));
 }
 /* Route-only arm has no H readback. Retiring D alone would race the wall
  * marker and allow run_start to rewrite commands still in use. */
 p->copies=0;p->run.count=0;p->share_wall_route=1;p->share_wall_set=1;
 p->stage.va=0x90000;p->list.va=0xa0000;p->run.used=4096;p->host.va=0xc0000;p->group_tables.va=0xb0000;p->table_bytes=8192;owner.copy_transfer.channel.aliases.token=77;
 assert(!prefill_run_post(&owner));
 assert(posted_done==push+PF_SEM_END/4 && posted_value==1);
 u32 *route_tail=push+PF_PUSH/4+p->push_words-14;
 assert(route_tail[1]==0x10000+PF_SEM_WALL+32 && route_tail[3]==1);
 assert(cpush[0]==0xfeed0000 && cpush[27]==0xfeed001b && cpush[28]==0x20050017 && p->table_dma_bytes==8192);
 assert(copy_done==push+PF_SEM_C/4 && copy_value==p->c_value);
 p->share_wall_route=0;
 /* Tail timestamps preserve the real D address/value, including upper VA,
  * FE_SYS and unrelated QMD flags. Retirement includes the trailing FE. */
 
 assert(!prefill_run_post(&owner));assert(posted_done==push+PF_SEM_END/4 && posted_value==1);
 /* Resident-only run still publishes descriptors and retires LIST, not C0. */
 p->c_value=0;p->cwords=28;
 assert(!prefill_run_post(&owner));assert(copy_done==push+PF_SEM_LIST/4 && copy_value==1);
 assert(prefill_drain(&owner)==1 && !p->ticket && !p->cticket);
 assert(ordered_publish>0 && p->pipelined_batches==expert_pipelines);
 /* The compute-attached fallback publishes the SAME two transfers and
  * waits LIST1, so table consumers never see an older CPU grouping. */
 assert(!prefill_run_copy(&owner));
 assert(push[PF_LIST_PUSH/4]==0xfeed0000 && push[PF_LIST_PUSH/4+27]==0xfeed001b);
 assert(posted_done==push+PF_SEM_LIST/4 && posted_value==1);
 assert(prefill_drain(&owner)==1);
 /* A CE publication outlives failed compute publication; drain before any
  * stage/list/Expert object is released or a new run overwrites storage. */
 p->ticket=91;p->cticket=92;compute_poll=0;
 assert(prefill_drain(&owner)==0 && p->ticket==91 && p->cticket==92);
 assert(prefill_run_start(&owner)==-EBUSY);
 compute_poll=1;copy_poll=0;
 assert(prefill_drain(&owner)==0 && !p->ticket && p->cticket==92);
 copy_poll=-5;assert(prefill_drain(&owner)==-5 && p->cticket==92);
 copy_poll=1;assert(prefill_drain(&owner)==1 && !p->cticket);
 assert(!prefill_run_start(&owner));p->run.count=1;p->run.root=0x60000;
 assert(!prefill_segment(&owner));
 assert(push[PF_PUSH/4+6+3]==0x1011 && p->cache_full_roots==1);
 /* Resident groups can follow PENDING earlier copies without changing
  * the order. A mixed group closes that predecessor before new copies. */
 struct mos_residency table[9]={0};u32 order[9]={0,1,2,3,4,5,6,7,8},saved[9];
 memcpy(saved,order,sizeof(order));
 for(u32 i=0;i<9;i++){table[i].flags=MOS_MEMORY_GPU;table[i].gpu_va=0x100000+i*4096;table[i].slot=i;}
 assert(!prefill_run_start(&owner));p->run.count=5;p->run.root=0x60000;
 p->copies=2;p->ring_wait=3;u32 before_words=p->push_words;
 assert(!prefill_group_start(&owner,table,order,0,3));
 assert(!prefill_group_start(&owner,table,order,3,3));
 assert(p->run.count==5 && p->copies==2 && p->push_words==before_words && p->resident_chain_groups==2);
 table[7].flags=MOS_MEMORY_RAM;
 assert(!prefill_group_start(&owner,table,order,6,3));
 assert(!p->run.count && !p->copies && p->c_value==1 && p->cwords==51);
 assert(!memcmp(order,saved,sizeof(order)));
 table[7].flags=MOS_MEMORY_GPU;table[7].gpu_va=0;
 assert(mos_prefill_group_needs_copy(table,order,6,3));
 table[7].gpu_va=0x200000;table[7].slot=-1;
 assert(mos_prefill_group_needs_copy(table,order,6,3));
 table[7].slot=7;assert(!mos_prefill_group_needs_copy(table,order,6,3));
 /* Timing closes the SAME chain and preserves D. PF0 marks the free QMD
  * secondary release; the ordered boundary waits on that release. */
 u32 timed[96]={0};timed[9]=11;timed[14]=5U<<20;
 p->run.count=1;p->run.root=0x60000;p->run.last=timed;p->qmd_time_marks=p->ce_time_marks=0;
 u32 d_before=p->d_value;
 assert(!prefill_share_boundary(&owner,PF_SEM_G0,true));
 assert(!p->run.count && p->d_value==d_before+1 && (timed[9]&0xffffU)==11);
 assert(p->qmd_time_marks==1U && p->ce_time_marks==0U);
 {
  assert(timed[9]>>16==9 && timed[24]==0x10000+PF_SEM_G0 && timed[26]==1);
  assert(prefill_share_qmd_mark(&owner,PF_SEM_G0)==-EINVAL); /* no live tail */
 }
 u32 *last_wait=push+PF_PUSH/4+p->push_words-6;
 assert(last_wait[0]==0x20050017 && last_wait[1]==0x10000+PF_SEM_G0 && last_wait[3]==1);
 memset(timed,0,sizeof(timed));timed[9]=11;timed[14]=5U<<20;
 p->run.count=1;p->run.root=0x60000;p->run.last=timed;
 assert(!prefill_share_boundary(&owner,PF_SEM_WALL,false));
 p->share_wall_route=1;p->share_wall_set=0;p->run.used=4096;
 assert(!prefill_run_post(&owner));
 assert(posted_done==push+PF_SEM_END/4 && posted_value==1);
 assert(prefill_drain(&owner)==1);



 /* Disk flush cannot retire at D while the stream's trailing G0 acquire
  * still owns its timestamp/commands. Simulate D already published but the
  * tail not yet executed: the actual chosen completion must remain pending. */
 assert(!prefill_run_start(&owner));p->run.count=1;p->run.root=0x60000;
 p->run.used=4096;p->share_wall_route=0;
 assert(!prefill_run_post(&owner));
 assert(posted_done==push+PF_SEM_END/4&&posted_value==1);
 push[PF_SEM_D/4]=p->d_value;push[PF_SEM_END/4]=~1U;
 assert(*posted_done!=posted_value); /* old D ticket would already retire */
 u32 *tail=push+PF_PUSH/4+p->push_words-14;
 assert(tail[0]==0x20050017&&tail[1]==0x10000+PF_SEM_D&&tail[3]==p->d_value);
 assert(tail[6]==0x20018000&&tail[10]==0x10000+PF_SEM_END&&tail[11]==1);
 push[PF_SEM_END/4]=1;assert(*posted_done==posted_value);
 assert(prefill_drain(&owner)==1);assert(!prefill_run_start(&owner));
 /* Every readback belongs to the Run's single final receipt. H remains
  * pending even if D is already visible, and is joined before END. */
 p->run.count=1;p->run.root=0x60000;p->run.used=4096;
 p->d2h=1;p->d2h_rows=2;p->buf.mixed=0xd0000;p->hmix.va=0xe0000;
 assert(!prefill_run_post(&owner));assert(!p->d2h);
 assert(posted_done==push+PF_SEM_END/4 && posted_value==1);
 u32 *readback_tail=push+PF_PUSH/4+p->push_words-20;
 assert(readback_tail[0]==0x20050017 && readback_tail[1]==0x10000+PF_SEM_D);
 assert(readback_tail[6]==0x20050017 && readback_tail[7]==0x10000+PF_SEM_H && readback_tail[9]==1);
 assert(readback_tail[12]==0x20018000 && readback_tail[16]==0x10000+PF_SEM_END);
 compute_poll=0;push[PF_SEM_D/4]=p->d_value;push[PF_SEM_H/4]=0;
 assert(prefill_drain(&owner)==0 && p->ticket && p->cticket);
 push[PF_SEM_H/4]=1;push[PF_SEM_END/4]=1;compute_poll=1;
 assert(prefill_drain(&owner)==1 && !p->ticket && !p->cticket);
 assert(histogram_copies==0&&activation_copies==1&&readback_batches==1);
 /* Device counts retire through H/END with or without a CPU-share D2H.
  * Both transfers share one readback batch and one terminal join. */
 for(unsigned share=0;share<2;share++) {
  assert(!prefill_run_start(&owner));p->run.count=1;p->run.root=0x60000;p->run.used=4096;
  p->cnt=0x100;p->counts_readback=true;p->d2h=share;
  p->buf.gu=0xf0000;p->rows.order=0x1000;p->order=0x800;p->bounds=0x200;p->choice_host=0x400;p->choice_readback=true;
  unsigned batches=readback_batches;
  assert(!prefill_run_post(&owner)&&!p->counts_readback&&!p->d2h);
  assert(histogram_copies==share+1&&activation_copies==share+1&&choice_copies==share+1&&row_copies==2*(share+1)&&readback_batches==batches+1);
  u32 *joined=push+PF_PUSH/4+p->push_words-20;
  assert(joined[7]==0x10000+PF_SEM_H&&joined[9]==1);
  assert(posted_done==push+PF_SEM_END/4&&posted_value==1);
  assert(prefill_drain(&owner)==1);
 }
 assert(!prefill_run_start(&owner));
 p->d_value=1;u32 start=p->push_words;
 assert(!prefill_share_mark(&owner,PF_SEM_WALL));
 u32 *marker=push+PF_PUSH/4+start;
 assert(marker[6]==0x20018000 && marker[7]==0xcab5 && marker[11]==1);
 assert(marker[14]==0x20050017 && marker[19]==4099);
 /* Both copy engines now have their own publication and credit. The
  * descriptor CE fences LIST; Expert CE commands contain no descriptor DMA. */
 owner.upload_transfer.lease=2;owner.upload_transfer.channel.aliases.token=88;
 assert(!prefill_run_start(&owner));assert(p->cwords==0);
 p->run.count=1;p->run.root=0x60000;p->run.used=4096;p->copies=2;
 assert(!prefill_run_post(&owner));
 assert(upload_done==push+PF_SEM_LIST/4&&upload_value==1&&p->upload_ticket);
 assert(copy_done==push+PF_SEM_C/4&&copy_value==1&&p->cticket);
 assert(push[PF_LIST_PUSH/4]==0xfeed0000&&cpush[0]==0xc0ff0000);
 compute_poll=0;assert(prefill_drain(&owner)==0&&p->ticket&&p->cticket&&p->upload_ticket);
 compute_poll=1;upload_poll=0;
 assert(prefill_drain(&owner)==0&&!p->ticket&&!p->cticket&&p->upload_ticket);
 assert(prefill_run_start(&owner)==-EBUSY);
 upload_poll=-EIO;assert(prefill_drain(&owner)==-EIO&&p->upload_ticket);
 upload_poll=1;assert(prefill_drain(&owner)==1&&!p->upload_ticket);
 /* A descriptor-only Run consumes no idle Expert-channel FIFO credit. */
 assert(!prefill_run_start(&owner));p->run.count=1;p->run.root=0x60000;p->run.used=4096;
 assert(!prefill_run_post(&owner)&&!p->cticket&&p->upload_ticket);
 assert(prefill_drain(&owner)==1);
 /* Failure after both CE posts retains both credits and their backing. */
 assert(!prefill_run_start(&owner));p->run.count=1;p->run.root=0x60000;p->run.used=4096;p->copies=2;
 fail_compute=1;assert(prefill_run_post(&owner)==-EIO&&!p->ticket&&p->cticket&&p->upload_ticket);
 assert(prefill_run_start(&owner)==-EBUSY);fail_compute=0;
 assert(prefill_drain(&owner)==1);
 return 0;
}
'''
functions=function('prefill_push')+function('prefill_run_start')+function('prefill_cpu_join')+function('prefill_segment')+function('prefill_group_start')+function('prefill_share_qmd_mark')+function('prefill_share_wait')+function('prefill_share_mark')+function('prefill_share_boundary')+function('prefill_run_copy')+function('prefill_run_post')+function('prefill_drain')
code=prefix+functions+main
with tempfile.TemporaryDirectory(prefix='modelos-share-commands-') as tmp:
 binary=str(Path(tmp)/'check')
 native=Path(tmp)/'libnative.rlib'
 native_library(str(native), crate_name='modelos_gpu_native')
 shim=ROOT/'serve/gpu-native/tests/support/command_link.rs'
 subprocess.run(['rustc','--edition=2021','--crate-type','cdylib',str(shim),'--extern','modelos_gpu_native='+str(native),'-o',str(Path(tmp)/'libnative.so'), '-Ldependency='+str(Path(str(native)).parent), '-Cpanic=abort'],check=True)
 subprocess.run(['cc','-std=gnu11','-Wall','-Wextra','-Werror','-Wno-misleading-indentation','-I',str(ROOT),'-x','c','-','-x','none','-L'+tmp,'-lnative','-Wl,-rpath,'+tmp,'-o',binary],input=code,text=True,check=True)
 subprocess.run([binary],check=True)
print('PASS actual commands: Expert CE independent; CPU X -> H2D/Y -> combine')

