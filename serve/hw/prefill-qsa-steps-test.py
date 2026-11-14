#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Actual host layout and QSA argument encoding keep all GPU step reads in VRAM."""
from pathlib import Path
import subprocess
import tempfile

root = Path(__file__).resolve().parents[2]
source = (root / 'serve/offload/prefill.c').read_text()
start = source.index('static int prefill_qsa(')
end = source.index('\n}', start) + 2
qsa = source[start:end]
start = source.index(' u64 e=g->experts,members=')
end = source.index(' rc=joint_object_new(&p->push,', start)
layout = source[start:end]
code = r'''
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
typedef uint8_t u8;typedef uint32_t u32;typedef uint64_t u64;typedef int32_t s32;typedef int64_t s64;
#define ALIGN(x,a) (((x)+(a)-1)&~((a)-1))
#define DIV_ROUND_UP(x,y) (((x)+(y)-1)/(y))
#define ARRAY_SIZE(a) (sizeof(a)/sizeof(*(a)))
#define min_t(t,a,b) ((t)(a)<(t)(b)?(t)(a):(t)(b))
#define max_t(t,a,b) ((t)(a)>(t)(b)?(t)(a):(t)(b))
enum {PF_MMQ_GROUP=16,PF_QUANT_BLOCK=128,PF_IDX_BLOCK=4,PF_IDX_THREADS=256,
 PF_SEL_BATCH=256,PF_TC_NB=32,PF_TC_ITER=4,PF_TC_QT=16,PF_TC_THREADS=128,
 PF_KV_APPEND_Z=8,PF_KV_APPEND_BLOCK=64,PF_TOPK_THREADS=1024,PF_ATTN_THREADS=128,
 PF_ATTN_SHARED=25520,PF_BLOCK=256};
enum {MOS_PREFILL_KV_APPEND,MOS_PREFILL_SPLIT_Q,MOS_PREFILL_INDEXER_FIRST,
 MOS_PREFILL_INDEXER_BLOCKS,MOS_PREFILL_INDEXER_TAIL,MOS_PREFILL_SCORES_TC,
 MOS_PREFILL_SCORES_TAIL,MOS_PREFILL_TOPK_REG,MOS_PREFILL_PROMPT_ATTN,MOS_PREFILL_GATE_ATTN};
#include "models/flash/weights.h"
#include "models/flash/decision.h"
#define PF_CPU_ROWS_MAX 1536U
#include "os/engine/inputs.h"
#include "os/mem/state/checkpoint.h"
static const struct mos_prefill_geometry mos_prefill_geometry={
 .layers=8,.experts=512,.n=2560,.heads=16,.head_dim=256,.kv_heads=2,.idx_heads=4,.idx_dim=128,.idx_top_k=128,
 .eps=1e-6,.attn_scale=0x3d3504f3};
static const struct mos_prefill_weight weight={.data=0x800000};
#define PF_WEIGHT(l,kind) ((void)(l),&weight)
static const struct mos_checkpoint_qsa indexers[2]={
 {.tail=0x800050000ULL,.dead=0x800060000ULL,.pooled=0x800070000ULL,.block_position=0x800080000ULL,.max_cells=8192,.pooled_rows=2050},
 {.max_cells=16384,.pooled_rows=4098}};
static const struct mos_checkpoint_q8 pools[3]={{
 .key=0x800010000ULL,.value=0x800020000ULL,.key_scale=0x800030000ULL,.value_scale=0x800040000ULL,
 .page_table=(const int *)1,.page_table_va=0x800090000ULL,.page_size=4}};
struct prefill_buffers {u64 mixed_h,kc,vc,qf,mixed_bf,mixed_bf_lo,idx_raw,q_idx,q,sel_ids,sel_scores,attn,attn_h,emb;};
struct buffer {void *cpu;u64 va,bytes;};
struct prefill_path {
 struct {struct mos_flash_weights weights;} source;
 struct buffer host,group_tables;u64 ids,slot,src,identity,bounds,cnt,order,ple,steps,pins,input_keys;u32 input_count;struct mos_flash_choice_layout choice;struct mos_flash_rows_layout rows;u64 choice_host;
 u32 table_bytes;struct prefill_buffers buf;s64 delta;
};
struct joint_owner {struct prefill_path prefill;struct mos_checkpoint_layout state_layout;};
static int prefill_slot_address(struct joint_owner *o,u64 *address){*address+=(u64)o->prefill.delta;return 0;}
struct prefill_args {u8 data[1024];u32 used;};
static void prefill_arg(struct prefill_args *a,const void *p,size_t n){
 size_t align=n%8==0?8:n%4==0?4:n%2==0?2:1,at=ALIGN(a->used,align);
 assert(at+n<=sizeof(a->data));memcpy(a->data+at,p,n);a->used=at+n;
}
#define PA64(a,x) do{u64 v=(x);prefill_arg((a),&v,8);}while(0)
#define PA32(a,x) do{u32 v=(x);prefill_arg((a),&v,4);}while(0)
#define PAF(a,x) do{float v=(x);prefill_arg((a),&v,4);}while(0)
static u64 arg64(const struct prefill_args *a,u32 at){u64 v;memcpy(&v,a->data+at,8);return v;}
static int joint_object_new(struct buffer *b,u32 tier,u64 bytes,u64 align){
 assert(align==4096);b->cpu=calloc(1,bytes);b->bytes=bytes;b->va=tier?0x500000000ULL:0x400000000ULL;
 if(b->cpu&&tier)memset(b->cpu,0xa5,bytes);return b->cpu?0:-ENOMEM;
}
static int prefill_native(struct joint_owner *o,const struct mos_prefill_weight *w,u64 x,u32 ld,u64 y,u32 ly,u32 rows){
 (void)o;(void)w;(void)x;(void)ld;(void)y;(void)ly;(void)rows;return 0;
}
static int prefill_bf16(struct joint_owner *o,const struct mos_prefill_weight *w,u64 x,u64 lo,u32 ld,u64 y,u32 ly,u32 rows){
 (void)lo;return prefill_native(o,w,x,ld,y,ly,rows);
}
static int prefill_rms_rows(struct joint_owner *o,u64 x,const struct mos_prefill_weight *w,u32 r,u32 c,u32 l){
 (void)o;(void)x;(void)w;(void)r;(void)c;(void)l;return 0;
}
static int prefill_rope(struct joint_owner *o,u64 x,u32 r,u32 h,u32 d,u32 l,u64 p){
 (void)o;(void)x;(void)r;(void)h;(void)d;(void)l;(void)p;return 0;
}
static int prefill_fwht(struct joint_owner *o,u64 x,u32 rows){(void)o;(void)x;(void)rows;return 0;}
static void prefill_rope_args(struct joint_owner *o,struct prefill_args *a){(void)o;(void)a;}
static u32 tc,tail,topk,attention;
static int prefill_launch(struct joint_owner *o,u32 kernel,u32 x,u32 y,u32 z,u32 bx,u32 by,u32 bz,u32 shared,const struct prefill_args *a){
 (void)x;(void)y;(void)z;(void)bx;(void)by;(void)bz;(void)shared;
 struct prefill_path *p=&o->prefill;u64 first=p->group_tables.va+p->steps;
 if(kernel==MOS_PREFILL_KV_APPEND){
  assert(arg64(a,24)==pools[0].page_table_va+(u64)p->delta&&arg64(a,32)==pools[0].page_size);
  assert(arg64(a,56)==pools[0].key+(u64)p->delta&&arg64(a,64)==pools[0].value+(u64)p->delta);
  assert(arg64(a,72)==pools[0].key_scale+(u64)p->delta&&arg64(a,80)==pools[0].value_scale+(u64)p->delta);
 }
 if(kernel==MOS_PREFILL_INDEXER_FIRST){
  assert(arg64(a,24)==indexers[0].dead+(u64)p->delta&&arg64(a,32)==indexers[0].pooled+(u64)p->delta);
 }
 if(kernel==MOS_PREFILL_PROMPT_ATTN)assert(arg64(a,24)==pools[0].key+(u64)p->delta&&arg64(a,72)==pools[0].page_table_va+(u64)p->delta);
 if(kernel==MOS_PREFILL_SCORES_TC){assert(arg64(a,16)==first+(u64)tc*256*16);tc++;}
 if(kernel==MOS_PREFILL_SCORES_TAIL){assert(arg64(a,16)==first+(u64)tail*256*16);tail++;}
 if(kernel==MOS_PREFILL_TOPK_REG){assert(arg64(a,8)==first+(u64)topk*256*16);topk++;}
 if(kernel==MOS_PREFILL_PROMPT_ATTN){assert(arg64(a,88)==first);attention++;}
 return 0;
}
static int allocate(struct joint_owner *o){
 struct prefill_path *p=&o->prefill;const struct mos_prefill_geometry *g=&mos_prefill_geometry;
 u64 t=512,tk=t*10,end=0;int rc;
 assert(!mos_flash_choice_layout(g->experts,tk,&p->choice));assert(!mos_flash_rows_layout(g->experts,tk,&p->rows));
'''
start=source.index(' u64 qz=(u64)g->heads*g->head_dim,cap=g->idx_top_k+PF_IDX_BLOCK-1,max_blocks=0;')
end=source.index('pooled_rows);',start)+len('pooled_rows);')
capacity=source[start:end]
code += layout + '\n return 0;\n}\n' + qsa
code += '\nstatic u64 actual_capacity(struct joint_owner *o){const struct mos_prefill_geometry *g=o->prefill.source.weights.geometry;\n'+capacity+'\n(void)qz;(void)cap;return max_blocks;}\n'
code += r'''
int main(void){
 struct joint_owner o={0};o.prefill.source.weights.geometry=&mos_prefill_geometry;
 o.state_layout.running.qsa=indexers;o.state_layout.running.qsa_layers=2;o.state_layout.positional=pools;o.state_layout.positional_count=3;assert(actual_capacity(&o)==4098);struct prefill_path *p=&o.prefill;assert(!allocate(&o));
 assert(p->group_tables.bytes>=p->slot+512*10*sizeof(s32));
 assert(p->slot==p->table_bytes&&p->ids>=p->table_bytes&&p->src>=p->table_bytes);
 assert(p->steps+512*16<=p->cnt&&p->cnt+512*sizeof(u32)<=p->table_bytes);
 assert(p->order>=p->table_bytes&&p->table_bytes<=p->host.bytes);
 assert(p->choice_host+p->rows.host_bytes<=p->table_bytes);
 assert(p->pins>=p->table_bytes&&p->pins+p->input_count*sizeof(struct mos_input_lease)<=p->host.bytes);
 _Static_assert(sizeof(struct mos_input_lease)==16,"input epoch ABI");
 _Static_assert(sizeof(struct mos_inputs)==24,"input borrow ABI");
 assert(p->input_count==8*512&&p->input_keys>=p->table_bytes);
 for(u32 i=0;i<p->input_count;i++)assert(((u32 *)((u8 *)p->host.cpu+p->input_keys))[i]==i);
 /* VRAM is not zeroed by allocation. The REAL published prefix must carry
  * every histogram zero, including when counters land in allocation padding. */
 assert(((u8 *)p->group_tables.cpu)[p->cnt]==0xa5);
 memcpy(p->group_tables.cpu,p->host.cpu,p->table_bytes);
 for(u32 e=0;e<512;e++)assert(!((u32 *)((u8 *)p->group_tables.cpu+p->cnt))[e]);
 assert(((u8 *)p->group_tables.cpu)[p->table_bytes]==0xa5);
 /* A device-produced slot survives every later LIST publication, even
  * though the same host offset now contains unrelated router output. */
 memset((u8 *)p->group_tables.cpu+p->slot,0x37,512*10*sizeof(s32));
 memset((u8 *)p->host.cpu+p->ids,0x66,512*10*sizeof(s32));
 memset((u8 *)p->host.cpu+p->src,0x55,512*10*sizeof(s32));
 for(u32 epoch=0;epoch<3;epoch++) {
  memcpy(p->group_tables.cpu,p->host.cpu,p->table_bytes);
  for(u32 i=0;i<512*10*sizeof(s32);i++)assert(((u8 *)p->group_tables.cpu)[p->slot+i]==0x37);
 }
 for(u32 test=0;test<2;test++){
  u32 rows=test?349:141;u64 p0=test?100:0;p->delta=test?-(s64)0x10000000:0;tc=tail=topk=attention=0;
  assert(prefill_qsa(&o,0,2,p0,rows)==-EINVAL&&!attention);
  assert(prefill_qsa(&o,0,0,UINT64_MAX,rows)==-EINVAL&&!attention);
  assert(!prefill_qsa(&o,0,0,p0,rows));
  assert(tc==DIV_ROUND_UP(rows,256)&&tail==tc&&topk==tc&&attention==1);
  s32 *steps=(s32 *)((u8 *)p->host.cpu+p->steps);
  for(u32 t=0;t<rows;t++){
   assert(steps[4*t]==(s32)(p0+t)&&steps[4*t+1]==(s32)(p0+t+1));
   assert(steps[4*t+2]==(s32)((p0+t+1)/4));
  }
 }
 free(p->host.cpu);free(p->group_tables.cpu);return 0;
}
'''
with tempfile.TemporaryDirectory(prefix='modelos-qsa-steps-') as directory:
    binary = Path(directory) / 'check'
    library=Path(directory)/'libdecision.so'
    subprocess.run(['rustc','--edition=2021','--crate-type=cdylib',str(root/'models/flash/decision.rs'),'-o',str(library)],check=True)
    subprocess.run(['cc', '-std=gnu11', '-Wall', '-Wextra', '-Werror', '-Wno-misleading-indentation',
                    '-I', str(root), '-x', 'c', '-', '-x', 'none',str(library),'-Wl,-rpath,'+directory,'-o', str(binary)], input=code, text=True, check=True)
    subprocess.run([str(binary)], check=True)
print('PASS actual QSA metadata: contiguous published prefix and VRAM scores/tail/top-k/attention steps, including second batch')
