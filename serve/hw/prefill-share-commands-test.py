#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compile actual CPU join/Expert segment functions against CPU transport fixtures."""
from pathlib import Path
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
#ifndef PF_MEASURE
#define PF_MEASURE 0
#endif
#include "serve/offload/prefill-share.h"
#include "serve/offload/expert-input.h"
#include "serve/offload/prefill-profile.h"
#include "serve/offload/prefill-cache.h"
#include "serve/offload/prefill-resident.h"
#define PF_CC_STRICT 0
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
struct prefill_list {u32 count;u64 root;u32 *last;u64 used;u32 phases;};
struct prefill_path {
 struct buffer push,cpush,hout,stage,list,stamp,host,group_tables;u32 table_bytes;u64 table_dma_bytes;struct prefill_list run;
 u32 push_words,cwords,copies,c_value,d_value,cpu_seq,use_cc,ring_wait,ring_wait_count,pipelined_batches;bool serial;
 struct mos_native_dma copy[32];u64 copy_bytes,copy_count,segments;
 u32 cache_full_roots,cache_reused_roots,resident_chain_groups;
 u32 qmd_time_marks,ce_time_marks;
 struct {bool active;} ple_job;
 struct mos_expert_input disk_input;u64 disk_ticket;bool disk_cc;u32 ring_epoch;
 u32 stamp_armed,stamp_n,profile_layer;u32 **stamp_q;
 u16 stamp_k[5461],stamp_layer[5461];u8 stamp_phase[5461];
 u32 share_wall_route,share_wall_set,d2h,d2h_rows,d2h_wait;u64 ticket,cticket;
 u32 share_gpu_pending;bool drain_tail;
 u64 gpu_last_ns,runs;
 struct buffer hmix;struct {u64 mixed;} buf;
};
static int mos_expert_input_poll_unused(struct mos_expert_input *i) {assert(!i);return -117;}
#define mos_expert_input_poll mos_expert_input_poll_unused
static int mos_expert_input_retire_unused(struct mos_expert_input *i) {assert(!i);return -16;}
#define mos_expert_input_retire mos_expert_input_retire_unused
struct joint_owner {struct prefill_path prefill;struct mos_native_channel channel,copy_channel;};
struct mos_prefill_geometry {u32 n;};
static const struct mos_prefill_geometry mos_prefill_geometry={2048};
static int prefill_ple_progress(struct prefill_path *p) {assert(!p->ple_job.active);return 1;}
static u32 *posted_done;static u32 posted_value;
static u32 *copy_done;static u32 copy_value,expert_pipelines,ordered_publish;
static int compute_poll=1,copy_poll=1;
static int joint_context_registers(struct joint_owner *o,u32 *words,u32 cap) {
 (void)o;(void)words;(void)cap;return 0;
}
int mos_native_poll(struct mos_native_channel *channel,u64 ticket) {
 assert(ticket);return channel->aliases.token==77?copy_poll:compute_poll;
}
int mos_native_post(struct mos_native_channel *channel,u64 push,u32 words,u32 *done,u32 value,u64 *ticket) {
 (void)push;(void)words;*ticket=1;posted_done=done;posted_value=value;
 if(channel->aliases.token==77){copy_done=done;copy_value=value;}return 0;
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
 assert(n==1||n==2);assert(cap>=17);
 if(n==2 && c[0].source==0x90000){ordered_publish++;
  assert(cap>=28 && c[0].destination==0xa0000 && c[0].release==0x10000+PF_SEM_LIST && c[0].bytes==4096 && c[0].value==1);
  assert(c[1].source==0xc0000 && c[1].destination==0xb0000 && c[1].bytes==8192);
  assert(c[1].release==c[0].release && c[1].value==1);
  for(u32 i=0;i<28;i++)out[i]=0xfeed0000+i;*words=28;return 0;
 }
 if(n==1)assert(c[0].source==0x20000 && c[0].destination==0x30000 && c[0].release==0x10000+PF_SEM_Y && c[0].value==42);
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
 p->push=(struct buffer){push,0x10000,sizeof(push)};p->cpush=(struct buffer){cpush,0x40000,sizeof(cpush)};
 p->use_cc=1;assert(!prefill_run_start(&owner));
 u32 *first=push+PF_PUSH/4;
 assert(p->cwords==28 && p->push_words==(PF_MEASURE==2?20:6) && first[0]==0x20050017);
 assert(first[1]==0x10000+PF_SEM_LIST && first[3]==1 && first[5]==3);
 if(PF_MEASURE==2){
  assert(first[6]==0x20018000 && first[10]==0x10000+PF_SEM_START);
  assert(first[14]==0x20050017 && first[15]==0x10000+PF_SEM_START);
  assert(first[17]==1 && first[19]==3);
 }
 p->runs=1;
 p->push_words=0;
 p->hout.va=0x20000;p->cpu_seq=41;p->cwords=7;
 assert(!prefill_cpu_join(&owner,0x30000,4096));
 u32 *w=push+PF_PUSH/4;
 assert(p->push_words==29 && p->cpu_seq==42 && p->cwords==7);
 assert(w[0]==0x20050017 && w[1]==0x10000+PF_SEM_X && w[3]==42 && w[5]==3);
 assert(w[6]==0xc0ff0000 && w[22]==0xc0ff0010);
 assert(w[23]==0x20050017 && w[24]==0x10000+PF_SEM_Y && w[26]==42 && w[28]==3);
 p->push_words=0;p->cwords=28;p->copies=2;p->use_cc=1;p->d_value=2;p->ring_wait=1;
 p->run.count=1;p->run.root=0x60000;
 p->copy[0]=(struct mos_native_dma){0x70000,0x80000,0x10000+PF_SEM_C,4096,0};p->copy[1]=p->copy[0];p->copy[1].source=0x71000;p->copy[1].destination=0x82000;
 assert(!prefill_segment(&owner));
 assert(w[15]==0x10 && p->cache_reused_roots==1 && !p->cache_full_roots);
 assert(p->cwords==51 && cpush[28]==0x20050017 && cpush[29]==0x10000+PF_SEM_RING);
 assert(cpush[31]==1 && cpush[33]==3 && cpush[34]==0xc0ff0000);
 assert(p->ring_wait_count==1 && !p->ring_wait && p->pipelined_batches==1 && expert_pipelines==1);
 for(u32 i=0;i<p->cwords;i++)if(cpush[i]==0x20050017)assert(cpush[i+1]!=0x10000+PF_SEM_X);
 /* First two ring halves can be copied without waiting on product-chain D.
  * A gather release counts every group, including resident-only prefixes. */
 for(u32 q=0;q<5;q++){
  p->cwords=28;p->push_words=0;p->copies=2;p->run.count=1;p->run.last=NULL;
  p->ring_wait=q<2?0:q-1;p->serial=0;u32 waits=p->ring_wait_count;
  assert(!prefill_segment(&owner));
  assert(p->cwords==(q<2?45:51));
  if(q>=2)assert(cpush[29]==0x10000+PF_SEM_RING && cpush[31]==q-1);
  assert(p->ring_wait_count==waits+(q>=2));
 }
 /* Serial diagnostics have no retained gather QMD: keep their whole D wait. */
 p->cwords=28;p->push_words=0;p->copies=2;p->run.count=1;p->serial=1;p->ring_wait=4;
 u32 old_d=p->d_value;assert(!prefill_segment(&owner));
 assert(cpush[29]==0x10000+PF_SEM_D && cpush[31]==old_d);p->serial=0;
 /* Route-only arm has no H readback. Retiring D alone would race the wall
  * marker and allow run_start to rewrite commands still in use. */
 p->copies=0;p->run.count=0;p->share_wall_route=1;p->share_wall_set=1;
 p->stage.va=0x90000;p->list.va=0xa0000;p->run.used=4096;p->host.va=0xc0000;p->group_tables.va=0xb0000;p->table_bytes=8192;owner.copy_channel.aliases.token=77;
 assert(!prefill_run_post(&owner));
 assert(posted_done==push+(PF_SEM_WALL+32)/4 && posted_value==1);
 assert(cpush[0]==0xfeed0000 && cpush[27]==0xfeed001b && cpush[28]==0x20050017 && p->table_dma_bytes==8192);
 assert(copy_done==push+PF_SEM_C/4 && copy_value==p->c_value);
 p->share_wall_route=0;
 /* Tail timestamps preserve the real D address/value, including upper VA,
  * FE_SYS and unrelated QMD flags. The post still retires original D. */
 if(PF_MEASURE==2){
  u32 q[96]={0},*slots[1]={q};q[9]=11|0x100;q[15]=0x10000;q[16]=3;q[17]=4;
  p->stamp.va=0x500060000ULL;p->stamp_q=slots;p->stamp_n=1;
  p->run.count=1;p->run.root=0x60000;p->run.last=q;
  u32 before=p->push_words;
  assert(!prefill_segment(&owner));
  assert(!slots[0] && q[9]==(9|0x100) && q[15]==0x60000 && q[16]==5 && q[17]==1);
  u32 *bridge=push+PF_PUSH/4+p->push_words-14;
  assert(p->push_words==before+6+6+8+14);
  assert(bridge[0]==0x20050017 && bridge[1]==0x60000 && bridge[2]==5 && bridge[3]==1 && bridge[5]==3);
  assert(bridge[6]==0x20018000 && bridge[7]==0xcab5);
  assert(bridge[8]==0x20038090 && bridge[9]==3 && bridge[10]==0x10000 && bridge[11]==4);
  assert(bridge[12]==0x200180c0 && bridge[13]==((1U<<26)|(1U<<2)|(1U<<3)));
  p->stamp_n=0;
 }
 assert(!prefill_run_post(&owner));assert(posted_done==push+PF_SEM_D/4 && posted_value==p->d_value);
 /* Disk flush cannot retire at D while the stream's trailing G0 acquire
  * still owns its timestamp/commands. Simulate D already published but the
  * tail not yet executed: the actual chosen completion must remain pending. */
 assert(!prefill_run_start(&owner));p->run.count=1;p->run.root=0x60000;
 p->drain_tail=true;p->run.used=4096;p->share_wall_route=0;
 assert(!prefill_run_post(&owner));
 assert(posted_done==push+PF_SEM_END/4&&posted_value==1);
 push[PF_SEM_D/4]=p->d_value;push[PF_SEM_END/4]=~1U;
 assert(*posted_done!=posted_value); /* old D ticket would already retire */
 u32 *tail=push+PF_PUSH/4+p->push_words-14;
 assert(tail[0]==0x20050017&&tail[1]==0x10000+PF_SEM_D&&tail[3]==p->d_value);
 assert(tail[6]==0x20018000&&tail[10]==0x10000+PF_SEM_END&&tail[11]==1);
 push[PF_SEM_END/4]=1;assert(*posted_done==posted_value);
 assert(prefill_drain(&owner)==1);assert(!prefill_run_start(&owner)&&!p->drain_tail);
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
 copy_poll=1;p->d2h_wait=1;push[PF_SEM_H/4]=0;
 assert(prefill_drain(&owner)==0 && !p->cticket && p->d2h_wait);
 push[PF_SEM_H/4]=1;assert(prefill_drain(&owner)==1 && !p->d2h_wait);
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
  * secondary release; diagnostics keep their later CE endpoint fence. */
 u32 timed[96]={0};timed[9]=11;timed[14]=5U<<20;
 p->run.count=1;p->run.root=0x60000;p->run.last=timed;p->qmd_time_marks=p->ce_time_marks=0;
 u32 d_before=p->d_value;
 assert(!prefill_share_boundary(&owner,PF_SEM_G0,true));
 assert(!p->run.count && p->d_value==d_before+1 && (timed[9]&0xffffU)==11);
 assert(p->qmd_time_marks==(PF_MEASURE?0U:1U) && p->ce_time_marks==(PF_MEASURE?1U:0U));
 if(!PF_MEASURE){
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
 assert(posted_done==push+PF_SEM_WALL/4 && posted_value==1);
 assert(prefill_drain(&owner)==1);



 return 0;
}
'''
functions=function('prefill_push')+function('prefill_acquire_geq','void')+function('prefill_run_start')+function('prefill_cpu_join')+function('prefill_segment_mark')+function('prefill_segment')+function('prefill_group_start')+function('prefill_share_qmd_mark')+function('prefill_share_wait')+function('prefill_share_mark')+function('prefill_share_boundary')+function('prefill_run_copy')+function('prefill_run_post')+function('prefill_drain')
code=prefix+functions+main
with tempfile.TemporaryDirectory(prefix='modelos-share-commands-') as tmp:
 binary=str(Path(tmp)/'check')
 for mode in (0,2):
  subprocess.run(['cc','-DPF_MEASURE='+str(mode),'-std=gnu11','-Wall','-Wextra','-Werror','-Wno-misleading-indentation','-I',str(ROOT),'-x','c','-','-o',binary],input=code,text=True,check=True)
  subprocess.run([binary],check=True)
print('PASS actual commands: Expert CE independent; CPU X -> H2D/Y -> combine')

# Diagnostic6 retires its last timestamp, so command/object storage cannot be
# reused at the earlier chain D. It leaves the real D/R/C methods unchanged.
segment_main=r'''
#include <stdarg.h>
static u32 seen_summary,seen_rows;
static void record(const char *format,...) {
 va_list a;va_start(a,format);
 if(strstr(format,"SEGMENT_SUMMARY")){
  assert(va_arg(a,u32)==2 && va_arg(a,u64)==2 && va_arg(a,u32)==1);seen_summary++;
 }else{
  assert(va_arg(a,u32)==12 && va_arg(a,u32)==1 && va_arg(a,u32)==9);
  assert(va_arg(a,u64)==100 && va_arg(a,u64)==400);seen_rows++;
 }
 va_end(a);
}
#define pr_info(...) record(__VA_ARGS__)
''' +function('prefill_segment_report','void')+r'''
int main(void) {
 (void)prefill_cpu_join;(void)prefill_run_copy;(void)prefill_group_start;(void)prefill_share_boundary;
 u32 push[4096]={0},cpush[1024]={0},stamps[16384*4]={0};
 struct joint_owner owner={0};struct prefill_path *p=&owner.prefill;
 p->push=(struct buffer){push,0x10000,sizeof(push)};p->cpush=(struct buffer){cpush,0x40000,sizeof(cpush)};
 p->stamp=(struct buffer){stamps,0x500060000ULL,sizeof(stamps)};p->use_cc=1;
 assert(!prefill_run_start(&owner));p->push_words=0;p->d_value=2;p->c_value=3;
 p->run.count=9;p->run.root=0x60000;p->run.phases=(1U<<2)|(1U<<3);p->profile_layer=7;
 assert(!prefill_segment(&owner));
 u32 *w=push+PF_PUSH/4;
 assert(p->push_words==68 && p->stamp_n==1 && p->d_value==3);
 assert(p->stamp_k[0]==9 && p->stamp_layer[0]==7 && p->stamp_phase[0]==12 && !p->run.phases);
 /* before marker, original D2/C3 waits, ready marker, root, D3 wait, done marker */
 assert(w[0]==0x20018000 && w[3]==5 && w[4]==0x60000);
 assert(w[8]==0x20050017 && w[10]==5 && w[11]==1);
 assert(w[14]==0x20050017 && w[15]==0x10000+PF_SEM_D && w[17]==2);
 assert(w[20]==0x20050017 && w[21]==0x10000+PF_SEM_C && w[23]==3);
 assert(w[26]==0x20018000 && w[30]==0x60010);
 assert(w[48]==0x20050017 && w[49]==0x10000+PF_SEM_D && w[51]==3);
 assert(w[54]==0x20018000 && w[58]==0x60020);
 p->stage.va=0x90000;p->list.va=0xa0000;p->run.used=4096;
 p->host.va=0xc0000;p->group_tables.va=0xb0000;p->table_bytes=8192;owner.copy_channel.aliases.token=77;
 assert(!prefill_run_post(&owner));assert(posted_done==stamps+8 && posted_value==1);
 assert(copy_done==push+PF_SEM_C/4 && copy_value==3);
 compute_poll=0;assert(prefill_drain(&owner)==0 && p->ticket && p->cticket);
 assert(prefill_run_start(&owner)==-EBUSY);
 compute_poll=1;copy_poll=0;assert(prefill_drain(&owner)==0 && !p->ticket && p->cticket);
 copy_poll=1;assert(prefill_drain(&owner)==1);
 /* A later route marker is still the last completion; never retire earlier. */
 p->share_wall_route=1;p->share_wall_set=1;
 assert(!prefill_run_post(&owner));assert(posted_done==push+(PF_SEM_WALL+32)/4 && posted_value==1);
 assert(prefill_drain(&owner)==1);
 p->stamp_n=2;p->segments=2;p->stamp_phase[1]=12;p->stamp_k[1]=9;
 *(u64 *)((u8 *)stamps+8)=100;*(u64 *)((u8 *)stamps+24)=200;*(u64 *)((u8 *)stamps+40)=600;
 *(u64 *)((u8 *)stamps+48+8)=300;*(u64 *)((u8 *)stamps+48+24)=200;
 prefill_segment_report(p);prefill_segment_report(p);assert(seen_summary==2 && seen_rows==2);
 /* Diagnostic bridges must complete BEFORE the route's CE time fence. */
 u32 route[96]={0};route[9]=11;route[14]=5U<<20;
 p->run.count=1;p->run.root=0x60000;p->run.last=route;
 p->qmd_time_marks=p->ce_time_marks=0;
 assert(!prefill_share_boundary(&owner,PF_SEM_WALL+32,false));
 assert(!p->qmd_time_marks && p->ce_time_marks==1 && !(route[9]>>16));
 u32 *route_wait=push+PF_PUSH/4+p->push_words-6;
 assert(route_wait[0]==0x20050017 && route_wait[1]==0x10000+PF_SEM_WALL+32 && route_wait[3]==1);
 p->run.used=4096;assert(!prefill_run_post(&owner));
 assert(posted_done==push+(PF_SEM_WALL+32)/4 && posted_value==1);
 assert(prefill_drain(&owner)==1);
 p->share_wall_route=0;p->stamp_n=16384*16/48;p->run.count=1;
 assert(prefill_segment(&owner)==-ENOSPC);
 return 0;
}
'''
with tempfile.TemporaryDirectory(prefix='modelos-segment-commands-') as tmp:
 binary=str(Path(tmp)/'check')
 subprocess.run(['cc','-DPF_MEASURE=6','-std=gnu11','-Wall','-Wextra','-Werror','-Wno-misleading-indentation','-I',str(ROOT),'-x','c','-','-o',binary],input=prefix+functions+segment_main,text=True,check=True)
 subprocess.run([binary],check=True)
print('PASS actual diagnostic segment: D/C before ready, real D unchanged, final timestamp and both tickets retire')
