#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Execute the actual route encoder: original router, histogram and GPU row placement."""
from pathlib import Path
import json,subprocess,sys,tempfile
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from models.flash.programs import KERNELS,modules,functions,sections
from serve.kernels.inventory import parameter_layout
role=next(n for n,row in enumerate(KERNELS) if row[0]=='group_count')
place_role=next(n for n,row in enumerate(KERNELS) if row[0]=='group_place')
source=(ROOT/'serve/offload/prefill.c').read_text()
def function(name,kind='int'):
 start=source.index('static '+kind+' '+name+'(');opening=source.index('{',start);depth=1;end=opening+1
 while depth:
  depth+=(source[end]=='{')-(source[end]=='}');end+=1
 return source[start:end]+'\n'
prefix=r'''
#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <string.h>
#include <assert.h>
#include <errno.h>
#include <stdio.h>
typedef uint8_t u8;typedef uint16_t u16;typedef uint32_t u32;typedef uint64_t u64;
#define READ_ONCE(x) (x)
#define ALIGN(x,a) (((x)+(a)-1)&~((a)-1))
#define DIV_ROUND_UP(n,d) (((n)+(d)-1)/(d))
#define PF_BLOCK 256U
#define PF_CPU_SHARE_AUTO 0xffffffffU
#define PF_SEM_WALL 288U
#define PF_SEM_GROUP 400U
#include "models/flash/prompt.h"
#include "models/flash/decision.h"
#include "serve/offload/prefill-share.h"
struct prefill_args {u8 data[1144];u32 n,used;int error;};
static struct mos_prefill_weight weight;
#define PF_WEIGHT(l,role) (&weight)
struct prefill_buffers {u64 mixed_bf,mixed_bf_lo,logits,w;};
struct prefill_path {
 struct mos_flash_prompt_source source;
 struct {void *cpu;u64 va;} host,group_tables,push,hmix;
 struct prefill_buffers buf;
 u64 ids,cnt,slot,src,fill;u32 group_seq,cpu_n_tasks;u64 choice_host;struct mos_flash_choice_layout choice;struct {u32 *last;} run;bool counts_readback,d2h,use_cc,share_wall_active,share_wall_route;
 u32 d2h_rows,share_wall_arm,share_wall_set;struct prefill_share_gate share_gate;
};
struct joint_owner {struct prefill_path prefill;struct {u32 cpu_share_permille;} policy;};
static const struct mos_prefill_geometry geometry={.n=2560,.experts=512,.top_k=10};
static int prefill_hc_read(struct joint_owner *o,u32 l,u32 half,u32 rows,bool normed) {
 (void)o;(void)l;(void)rows;(void)normed;assert(half==1);return 0;
}
static int prefill_bf16(struct joint_owner *o,const struct mos_prefill_weight *w,u64 hi,u64 lo,u32 width,u64 dst,u32 cols,u32 rows) {
 (void)o;(void)hi;(void)lo;(void)dst;(void)rows;assert(w==&weight&&width==2560&&cols==512);return 0;
}
static u32 launches,kinds[2],grids[2],shared[2];static int fail,release_error;
static u32 qmd[96],released_value,releases;static u64 released_address;
static struct prefill_args arguments[2];
static int prefill_launch(struct joint_owner *o,u32 k,u32 gx,u32 gy,u32 gz,u32 bx,u32 by,u32 bz,u32 dynamic,const struct prefill_args *a) {
 (void)o;assert(launches<2&&gy==1&&gz==1&&bx==256&&by==1&&bz==1&&!a->error);
 kinds[launches]=k;grids[launches]=gx;shared[launches]=dynamic;arguments[launches]=*a;
 return ++launches==(u32)fail?-EIO:0;
}
static int mos_native_secondary_release(u32 *last,u64 address,u32 value,u32 timestamp) {
 assert(last==qmd&&!timestamp);releases++;released_address=address;released_value=value;return release_error;
}
static int prefill_choice(struct joint_owner *o,u32 l,bool armed){(void)o;(void)l;(void)armed;return 0;}
static int prefill_share_boundary(struct joint_owner *o,u32 offset,bool ordered){(void)o;assert(!ordered&&offset>=288);return 0;}
'''
macros='\n'.join(t for t in source.splitlines() if t.startswith(('#define PA64(', '#define PA32(')))+'\n'
walk=source.index('static int prefill_moe_walk(')
a=source.index(' u32 counted=0;',walk);b=source.index(' /* Resident groups need',a)
validation='static int actual_counts(u32 *cnt,u32 e_count,u32 entries,u32 *order,u32 *out) {u32 n=0;\n'+source[a:b]+'*out=n;return 0;}\n'
main=r'''
static struct joint_owner owner;static u64 table[1024],semaphores[64];
static void fresh(void) {
 memset(&owner,0,sizeof(owner));memset(table,77,sizeof(table));memset(semaphores,0,sizeof(semaphores));
 owner.prefill.host.cpu=table;owner.prefill.host.va=0x100000;owner.prefill.group_tables.va=0x200000;
 owner.prefill.push.cpu=semaphores;owner.prefill.cnt=64;owner.prefill.ids=4096;
 owner.prefill.source.weights.geometry=&geometry;launches=fail=releases=release_error=0;
 owner.prefill.push.va=0x300000;owner.prefill.run.last=qmd;
 owner.prefill.choice_host=4096;
 owner.prefill.fill=4096;owner.prefill.slot=8192;owner.prefill.src=12288;
}
static u64 at64(u32 which,u32 offset){u64 v;memcpy(&v,arguments[which].data+offset,8);return v;}
static u32 at32(u32 which,u32 offset){u32 v;memcpy(&v,arguments[which].data+offset,4);return v;}
int main(void) {
 u32 cnt[4]={2,0,3,0},order[5]={9,9,9,9,77},n=0;
 assert(!actual_counts(cnt,4,5,order,&n)&&n==2&&order[0]==0&&order[1]==2&&order[4]==77);
 assert(actual_counts(cnt,4,4,order,&n)==-ERANGE);
 assert(actual_counts(cnt,4,6,order,&n)==-ERANGE);
 cnt[0]=0xffffffffU;assert(actual_counts(cnt,4,5,order,&n)==-ERANGE&&order[4]==77);
 for(u32 rows=1;rows<=2048;rows=rows==1?141:rows==141?2048:2049) {
  fresh();assert(!prefill_moe_route(&owner,3,rows,true));
  assert(launches==2&&kinds[0]==MOS_PREFILL_ROUTE16&&kinds[1]==MOS_PREFILL_GROUP_COUNT);
  assert(grids[0]==DIV_ROUND_UP(rows,8)&&grids[1]==DIV_ROUND_UP(rows*10,256));
  assert(!shared[0]&&shared[1]==512*4&&owner.prefill.counts_readback&&!owner.prefill.d2h);
  assert(arguments[1].n==4&&arguments[1].used==32);
  assert(at64(1,0)==0x101000&&at64(1,8)==rows*10&&at32(1,16)==512);
  assert(!at32(1,20)&&at64(1,24)==0x200040);
  for(u32 i=0;i<512;i++)assert(!((u32 *)((u8 *)table+64))[i]);
  assert(((u8 *)table)[63]==77&&((u8 *)table)[64+512*4]==77);
 }
 fresh();owner.policy.cpu_share_permille=500;owner.prefill.use_cc=true;owner.prefill.hmix.cpu=table;
 assert(!prefill_moe_route(&owner,0,141,true)&&owner.prefill.d2h&&owner.prefill.d2h_rows==141&&owner.prefill.counts_readback);
 fresh();owner.policy.cpu_share_permille=500;owner.prefill.use_cc=true;owner.prefill.hmix.cpu=table;
 owner.prefill.cpu_n_tasks=4;
 assert(!prefill_moe_route(&owner,1,141,true)&&owner.prefill.d2h&&owner.prefill.counts_readback);
 assert(owner.prefill.cpu_n_tasks==4); /* submit owns the preceding layer's CPU work */
 for(fail=1;fail<=2;) {
  int rejected=fail;fresh();fail=rejected;
  assert(prefill_moe_route(&owner,0,141,true)==-EIO&&!owner.prefill.counts_readback);
  assert(launches==(u32)rejected);fail=rejected+1;
 }
 for(u32 rows=1;rows<=2048;rows=rows==1?141:rows==141?2048:2049) {
  fresh();owner.prefill.group_seq=17;
  assert(!prefill_moe_place(&owner,rows)&&launches==1&&kinds[0]==MOS_PREFILL_GROUP_PLACE);
  assert(grids[0]==DIV_ROUND_UP(rows*10,256)&&!shared[0]);
  assert(arguments[0].n==7&&arguments[0].used==80);
  assert(at64(0,0)==0x101000&&at64(0,8)==rows*10&&at32(0,16)==10&&at32(0,20)==512);
  assert(!at64(0,24)&&!at64(0,32)&&at64(0,40)==0x201000&&!at64(0,48)&&!at64(0,56));
  assert(at64(0,64)==0x202000&&at64(0,72)==0x103000);
  assert(releases==1&&released_address==0x300000+400&&released_value==18&&owner.prefill.group_seq==18);
 }
 fresh();owner.prefill.group_seq=0xffffffffU;
 assert(prefill_moe_place(&owner,141)==-EOVERFLOW&&!launches&&!releases);
 fresh();fail=1;assert(prefill_moe_place(&owner,141)==-EIO&&!releases&&!owner.prefill.group_seq);
 fresh();release_error=-EINVAL;
 assert(prefill_moe_place(&owner,141)==-EINVAL&&launches==1&&!owner.prefill.group_seq);
 printf("%u %u\n",MOS_PREFILL_GROUP_COUNT,MOS_PREFILL_GROUP_PLACE);
 return 0;
}
'''
with tempfile.TemporaryDirectory(prefix='modelos-route-') as temporary:
 p=Path(temporary);(p/'test.c').write_text(prefix+function('prefill_arg','void')+macros+function('prefill_moe_route')+function('prefill_moe_place')+validation+main)
 subprocess.run(['cc','-std=gnu11','-O1','-g','-Wall','-Wextra','-Werror','-fsanitize=address,undefined','-I',str(ROOT),str(p/'test.c'),'-o',str(p/'test')],check=True)
 index=subprocess.check_output([str(p/'test')],text=True).strip()
 assert list(map(int,index.split()))==[role,place_role],(index,role,place_role)
print('PASS actual route encoder: original histogram ABI, LIST zero initialization, CPU-share readback, original placement ABI, generation releases and rejected publications')
config=json.loads((ROOT/'serve/image/inputs.json').read_text())['offload_data']
executable=Path(config['prefill_executable'])
if executable.is_file():
 found=[(blob,name) for blob in modules(executable) for name in functions(blob)
        if name.startswith('_ZN6strata7prefill5fused') and '12count_kernel' in name]
 assert len(found)==1,len(found)
 blob,name=found[0]
 records={name:dict(data=blob[row[4]:row[4]+row[5]]) for name,row in sections(blob)}
 assert parameter_layout(records,name)==[(0,0,8),(1,8,8),(2,16,4),(3,24,8)]
 places=[(blob,name) for blob in modules(executable) for name in functions(blob)
         if name.startswith('_ZN6strata7prefill5fused') and '12place_kernel' in name]
 assert len(places)==1,len(places)
 blob,name=places[0]
 records={name:dict(data=blob[row[4]:row[4]+row[5]]) for name,row in sections(blob)}
 assert parameter_layout(records,name)==[(0,0,8),(1,8,8),(2,16,4),(3,20,4),(4,24,40),(5,64,8),(6,72,8)]
 print('PASS original saved cubin parameter ABI and actual C/producer histogram role')
else:
 print('SKIP original cubin metadata: serving asset unavailable')
