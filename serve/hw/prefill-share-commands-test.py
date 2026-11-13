#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compile actual CPU join/Expert segment functions against CPU transport fixtures."""
from pathlib import Path
import subprocess
import tempfile
ROOT=Path(__file__).resolve().parents[2]
s=(ROOT/'serve/offload/prefill.c').read_text()
def function(name,kind='int'):
 start=s.index('static '+kind+' '+name+'(')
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
typedef uint8_t u8;typedef uint32_t u32;typedef uint64_t u64;
#include "serve/gpu-native/native.h"
#define PF_MEASURE 0
#define PF_CC_STRICT 0
#define PF_PUSH 4096
#define PF_SEM_D 0
#define PF_SEM_C 16
#define PF_SEM_X 48
#define PF_SEM_Y 56
#define PF_SEM_H 52
#define PF_SEM_WALL 288
#define WRITE_ONCE(x,v) ((x)=(v))
struct buffer {void *cpu;u64 va,bytes;};
struct prefill_list {u32 count;u64 root;u32 *last;};
struct prefill_path {
 struct buffer push,cpush,hout;struct prefill_list run;
 u32 push_words,cwords,copies,c_value,d_value,cpu_seq,use_cc;
 struct mos_native_dma copy[32];u64 copy_bytes,copy_count,segments;
 u32 stamp_armed,stamp_n;u32 **stamp_q;
 u32 share_wall_route,share_wall_set,d2h,d2h_rows,d2h_wait;u64 ticket,cticket;
 struct buffer hmix;struct {u64 mixed;} buf;
};
struct joint_owner {struct prefill_path prefill;struct mos_native_channel channel,copy_channel;};
struct mos_prefill_geometry {u32 n;};
static const struct mos_prefill_geometry mos_prefill_geometry={2048};
static u32 *posted_done;static u32 posted_value;
int mos_native_post(struct mos_native_channel *channel,u64 push,u32 words,u32 *done,u32 value,u64 *ticket) {
 (void)channel;(void)push;(void)words;*ticket=1;posted_done=done;posted_value=value;return 0;
}
int mos_native_pushbuffer(u64 root,u32 out[8]) {(void)root;memset(out,0,32);return 0;}
int mos_native_acquire_pushbuffer(u64 address,u32 value,u32 out[6]) {
 out[0]=0x20050017;out[1]=(u32)address;out[2]=(u32)(address>>32);out[3]=value;out[4]=out[5]=0;return 0;
}
int mos_native_dma_batch_pushbuffer(const struct mos_native_dma *c,size_t n,u32 *out,size_t cap,size_t *words) {
 assert(n==1||n==2);assert(cap>=17);
 if(n==1)assert(c[0].source==0x20000 && c[0].destination==0x30000 && c[0].release==0x10000+PF_SEM_Y && c[0].value==42);
 else assert(c[0].release==0x10000+PF_SEM_C && c[0].value==1 && c[1].value==1);
 for(u32 i=0;i<17;i++)out[i]=0xc0ff0000+i;*words=17;return 0;
}
int mos_native_dma_batch_pipelined_pushbuffer(const struct mos_native_dma *c,size_t n,u32 *out,size_t cap,size_t *words) {
 return mos_native_dma_batch_pushbuffer(c,n,out,cap,words);
}
'''
main=r'''
int main(void) {
 u32 push[2048]={0},cpush[1024]={0};struct joint_owner owner={0};struct prefill_path *p=&owner.prefill;
 p->push=(struct buffer){push,0x10000,sizeof(push)};p->cpush=(struct buffer){cpush,0x40000,sizeof(cpush)};
 p->hout.va=0x20000;p->cpu_seq=41;p->cwords=7;
 assert(!prefill_cpu_join(&owner,0x30000,4096));
 u32 *w=push+PF_PUSH/4;
 assert(p->push_words==29 && p->cpu_seq==42 && p->cwords==7);
 assert(w[0]==0x20050017 && w[1]==0x10000+PF_SEM_X && w[3]==42 && w[5]==3);
 assert(w[6]==0xc0ff0000 && w[22]==0xc0ff0010);
 assert(w[23]==0x20050017 && w[24]==0x10000+PF_SEM_Y && w[26]==42 && w[28]==3);
 p->push_words=0;p->cwords=0;p->copies=2;p->use_cc=1;p->d_value=2;
 p->run.count=1;p->run.root=0x60000;
 p->copy[0]=(struct mos_native_dma){0x70000,0x80000,0x10000+PF_SEM_C,4096,0};p->copy[1]=p->copy[0];
 assert(!prefill_segment(&owner));
 assert(p->cwords==23 && cpush[0]==0x20050017 && cpush[1]==0x10000+PF_SEM_D);
 assert(cpush[3]==1 && cpush[5]==3 && cpush[6]==0xc0ff0000);
 for(u32 i=0;i<p->cwords;i++)if(cpush[i]==0x20050017)assert(cpush[i+1]!=0x10000+PF_SEM_X);
 /* Route-only arm has no H readback. Retiring D alone would race the wall
  * marker and allow run_start to rewrite commands still in use. */
 p->copies=0;p->run.count=0;p->share_wall_route=1;p->share_wall_set=1;
 assert(!prefill_run_post(&owner));
 assert(posted_done==push+(PF_SEM_WALL+32)/4 && posted_value==1);
 p->share_wall_route=0;
 assert(!prefill_run_post(&owner));assert(posted_done==push+PF_SEM_D/4 && posted_value==p->d_value);
 return 0;
}
'''
code=prefix+function('prefill_push')+function('prefill_acquire_geq','void')+function('prefill_cpu_join')+function('prefill_segment')+function('prefill_run_post')+main
with tempfile.TemporaryDirectory(prefix='modelos-share-commands-') as tmp:
 binary=str(Path(tmp)/'check')
 subprocess.run(['cc','-std=gnu11','-Wall','-Wextra','-Werror','-Wno-misleading-indentation','-I',str(ROOT),'-x','c','-','-o',binary],input=code,text=True,check=True)
 subprocess.run([binary],check=True)
print('PASS actual commands: Expert CE independent; CPU X -> H2D/Y -> combine')
