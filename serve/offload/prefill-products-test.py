#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Actual MMQ product composition, global row operands and plane transfer ranges."""
from pathlib import Path
import json,subprocess,sys,tempfile
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
source=(ROOT/'serve/offload/prefill.c').read_text()
def function(name):
 a=source.index('static int '+name+'(');b=source.index('{',a);depth=1;end=b+1
 while depth:
  depth+=(source[end]=='{')-(source[end]=='}');end+=1
 return source[a:end]+'\n'
code=r"""
#include <assert.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <errno.h>
typedef uint8_t u8;typedef uint16_t u16;typedef uint32_t u32;typedef uint64_t u64;typedef int64_t s64;
#define ARRAY_SIZE(a) (sizeof(a)/sizeof(*(a)))
#define DIV_ROUND_UP(n,d) (((n)+(d)-1)/(d))
#define min_t(t,a,b) ((t)(a)<(t)(b)?(t)(a):(t)(b))
#define max_t(t,a,b) ((t)(a)>(t)(b)?(t)(a):(t)(b))
#include "serve/offload/residency.h"
#include "serve/offload/prefill-resident.h"
#include "serve/offload/prefill-share.h"
#include "serve/gpu-native/native.h"
#include "models/flash/prompt.h"
enum {PF_MMQ_GROUP=16,PF_STAGE_GROUP=32,PF_MMQ_TAIL=4096,PF_BLOCK=256,PF_SEM_C=16,PF_SEM_RING=368};
struct prefill_args {u8 data[1144];u32 n,used;int error;};
static void prefill_arg(struct prefill_args *a,const void *v,u32 bytes){assert(a->used+bytes<=sizeof(a->data));memcpy(a->data+a->used,v,bytes);a->used+=bytes;a->n++;}
#define PA64(a,x) do{u64 v=(x);prefill_arg((a),&v,8);}while(0)
#define PA32(a,x) do{u32 v=(x);prefill_arg((a),&v,4);}while(0)
#define PA8(a,x) do{u8 v=(x);prefill_arg((a),&v,1);}while(0)
struct prefill_buffers {u64 ring,grp_gu,grp_d,gu,h,hq,dm,xq;};
struct prefill_path {
 struct mos_flash_prompt_source source;struct prefill_buffers buf;
 struct {u64 va;} group_tables,push;struct {u32 *last;} run;
 u64 bounds,identity,ring_stride,resident,copy_bytes,copy_count;
 u32 ring_wait,ring_epoch,ring_release_count,copies;bool use_cc;
 struct mos_native_dma copy[32];
};
struct image {struct mos_strata_expert_format formats[1];};
struct joint_owner {struct prefill_path prefill;struct {struct {struct image *image;} binding;struct {struct mos_residency *residency;} tier;} instance;};
"""
a=source.index('struct prefill_product {');b=source.index('};',a)+2
code+=source[a:b]+'\n'
code+=r"""
static struct mos_prefill_geometry geometry={.experts=40,.n=16,.ff=4};
static struct joint_owner owner;static struct image image;static struct mos_residency placements[40];
static u32 keys[33],counts[40],qmd[96],gathers,products,quantizes,swiglus,starts,disk_reads,release_values[6],flushes[6],nflush;
static u32 mode,max_copies,release_n;static int fail_start,disk_error,launch_error;
static u64 at64(const struct prefill_args *a,u32 at){u64 v;memcpy(&v,a->data+at,8);return v;}
static u32 at32(const struct prefill_args *a,u32 at){u32 v;memcpy(&v,a->data+at,4);return v;}
static int prefill_disk_flush(struct joint_owner *o,u32 group){assert(nflush<6);flushes[nflush++]=group;o->prefill.ring_epoch=group;return 0;}
static int prefill_group_start(struct joint_owner *o,const struct mos_residency *r,const u32 *order,u32 first,u32 count){
 assert(r==placements&&order==keys&&first==(starts%3)*16&&count==(first==32?1:16));starts++;o->prefill.copies=0;return fail_start;
}
static int prefill_disk_copy(struct joint_owner *o,u32 layer,u32 expert,u64 ring){
 assert(o==&owner&&!layer&&expert==18&&ring>=o->prefill.buf.ring);disk_reads++;return disk_error;
}
static int prefill_quantize(struct joint_owner *o,u32 type,u64 x,u64 slot,u64 out,u32 cols,u32 rows,u32 capacity,u32 per){
 assert(o==&owner&&type==12&&x==o->prefill.buf.h&&!slot&&out==o->prefill.buf.hq);
 assert(cols==4&&rows==66&&capacity==73&&!per&&products==3&&swiglus==1);quantizes++;return 0;
}
static int prefill_mmq(struct joint_owner *o,const struct prefill_product *p){
 u32 phase=products/3,q=products%3;struct prefill_path *s=&o->prefill;
 assert(products<6&&gathers==products+1&&p->n==(q==2?1:16)&&p->max_rows==3&&p->total_rows==73);
 assert(p->bounds==s->group_tables.va+s->bounds+q*16*4&&p->ids==s->group_tables.va+s->identity);
 assert(p->dst==(phase?s->buf.dm:s->buf.gu)&&p->xq==(phase?s->buf.hq:s->buf.xq));
 assert(p->w==(phase?s->buf.grp_d:s->buf.grp_gu)&&p->type==(phase?12:8));
 assert(p->w_rows==(phase?16:8)&&p->w_cols==(phase?4:16)&&p->ld_dst==(phase?16:8));
 assert(p->expert_bytes==(phase?256:512));if(phase)assert(quantizes==1);products++;return 0;
}
int mos_native_secondary_release(u32 last[96],u64 signal,u32 value,u32 stamp){
 assert(last==qmd&&signal==owner.prefill.push.va+PF_SEM_RING&&!stamp&&release_n<6);
 release_values[release_n++]=value;return 0;
}
"""
code+=r"""
static int prefill_launch(struct joint_owner *o,u32 kind,u32 gx,u32 gy,u32 gz,u32 bx,u32 by,u32 bz,u32 shared,const struct prefill_args *a){
 struct prefill_path *p=&o->prefill;assert(bx==256&&by==1&&bz==1&&gz==1&&!shared&&!a->error);p->run.last=qmd;
 if(kind==MOS_PREFILL_MMQ_SWIGLU){assert(products==3&&quantizes==0&&gy==1&&gx==2&&a->used==33);
  assert(at64(a,0)==p->buf.gu&&at64(a,8)==p->buf.h&&at64(a,16)==66&&at64(a,24)==4&&!a->data[32]);swiglus++;return 0;}
 assert(kind==MOS_PREFILL_GROUP_GATHER&&a->used==224&&a->n==9&&gathers<6);
 u32 phase=gathers/3,q=gathers%3,n=q==2?1:16,first=q*16;
 assert(gx==3&&gy==n&&at32(a,168)==0&&at32(a,172)==n);
 assert(at64(a,176)==(phase?0:16)&&at64(a,184)==(phase?16:0)&&at64(a,192)==256);
 assert(at64(a,128)==image.formats[0].up_offset/16&&at64(a,136)==40&&at64(a,144)==32&&at64(a,152)==16);
 assert(at64(a,200)==p->buf.grp_gu&&at64(a,208)==p->buf.grp_d&&!at64(a,216));
 u32 copy=0;
 for(u32 i=0;i<n;i++){
  const struct mos_residency *r=placements+first+i;u64 ring=p->buf.ring+(u64)prefill_ring_slot(gathers,i,32,16)*p->ring_stride;
  if(r->flags&MOS_STRATA_GPU){assert(at64(a,i*8)==r->gpu_va);continue;}
  assert(at64(a,i*8)==ring);if(!(r->flags&MOS_STRATA_RAM))continue;
  u32 chunks=phase?1:image.formats[0].up_offset==256?1:2;
  for(u32 j=0;j<chunks;j++){
   struct mos_native_dma *c=p->copy+copy++;
   u64 offset=phase?640:j?image.formats[0].up_offset:0;
   u32 bytes=!phase&&chunks==1?512:256;
   assert(c->source==r->ram_gpu_va+offset&&c->destination==ring+offset&&c->bytes==bytes);
  }
 }
 assert(copy==p->copies);if(copy>max_copies)max_copies=copy;
 gathers++;return launch_error;
}
"""
code+=function('prefill_copy')+function('prefill_moe_gather')+function('prefill_moe_products')
code+=r"""
static void fresh(u32 config){
 memset(&owner,0,sizeof(owner));memset(&image,0,sizeof(image));memset(placements,0,sizeof(placements));
 struct prefill_path *p=&owner.prefill;p->source.weights.geometry=&geometry;p->use_cc=config!=4;
 p->group_tables.va=0x200000;p->push.va=0x300000;p->bounds=128;p->identity=1024;p->ring_stride=1024;
 p->buf=(struct prefill_buffers){0x400000,0x500000,0x600000,0x700000,0x800000,0x900000,0xa00000,0xb00000};
 owner.instance.binding.image=&image;owner.instance.tier.residency=placements;
 image.formats[0]=(struct mos_strata_expert_format){.gu_type=8,.down_type=12,.up_offset=config==1?256:320,.down_offset=640,.blob_bytes=960};
 for(u32 e=0;e<40;e++){placements[e]=(struct mos_residency){.flags=MOS_STRATA_RAM,.ram_gpu_va=0x10000000+e*4096,.slot=-1};counts[e]=e%3+1;}
 for(u32 e=0;e<33;e++)keys[e]=e;
 if(config==0){placements[0]=(struct mos_residency){.flags=MOS_STRATA_GPU,.gpu_va=0xc00000,.slot=0};placements[18].flags=MOS_MEMORY_DISK;}
 if(config==3)for(u32 e=0;e<33;e++)placements[e]=(struct mos_residency){.flags=MOS_STRATA_GPU,.gpu_va=0xc00000+e*4096,.slot=(int)e};
 gathers=products=quantizes=swiglus=starts=disk_reads=nflush=release_n=max_copies=0;
 fail_start=disk_error=launch_error=0;mode=config;
}
int main(void){
 for(u32 config=0;config<5;config++){
  fresh(config);assert(!prefill_moe_products(&owner,0,keys,counts,33,66,73,512,256));
  assert(gathers==6&&products==6&&quantizes==1&&swiglus==1&&starts==6);
  u32 ram=config==0?31:config==3?0:33;
  assert(owner.prefill.copy_bytes==(u64)ram*768&&owner.prefill.copy_count==(u64)ram*(config==1?2:3));
  assert(owner.prefill.resident==(config==0?1:config==3?33:0));
  assert(disk_reads==(config==0?2:0));
  if(config==0)assert(nflush==2&&flushes[0]==1&&flushes[1]==4);
  if(config==2)assert(max_copies==32);
  assert(release_n==(config==4?0:6));for(u32 i=0;i<release_n;i++)assert(release_values[i]==i+1);
 }
 fresh(0);assert(!prefill_moe_products(&owner,0,0,0,0,0,7,512,256)&&!gathers&&!products&&!quantizes);
 fresh(0);image.formats[0].up_offset=800;
 assert(prefill_moe_products(&owner,0,keys,counts,33,66,73,512,256)==-EINVAL&&!starts&&!owner.prefill.copy_count);
 fresh(0);fail_start=-EIO;assert(prefill_moe_products(&owner,0,keys,counts,33,66,73,512,256)==-EIO&&!gathers);
 fresh(0);disk_error=-EIO;assert(prefill_moe_products(&owner,0,keys,counts,33,66,73,512,256)==-EIO&&products==1&&disk_reads==1&&!quantizes);
 fresh(0);launch_error=-EIO;assert(prefill_moe_products(&owner,0,keys,counts,33,66,73,512,256)==-EIO&&!products&&!release_n);
 return 0;
}
"""
with tempfile.TemporaryDirectory(prefix='modelos-products-') as temporary:
 p=Path(temporary);(p/'test.c').write_text(code)
 subprocess.run(['cc','-std=gnu11','-Wall','-Wextra','-Werror','-fsanitize=address,undefined','-I',str(ROOT),str(p/'test.c'),'-o',str(p/'test')],check=True)
 subprocess.run([str(p/'test')],check=True)
print('PASS actual global GU/H/D rows: original product operands, one H quantization, exact plane transfers, monotonic ring epochs, GPU/RAM/disk and errors')

# The original opaque gather ABI accepts independent GU/down work lengths.
from models.flash.programs import modules,functions,sections
from serve.kernels.inventory import parameter_layout
config=json.loads((ROOT/'serve/image/inputs.json').read_text())['offload_data']
executable=Path(config['prefill_executable'])
if executable.is_file():
 found=[(blob,name) for blob in modules(executable) for name in functions(blob)
        if name.startswith('_ZN6strata7prefill3mmq') and '19copy16_group_kernel' in name]
 assert len(found)==1,len(found)
 blob,name=found[0]
 records={key:dict(data=blob[row[4]:row[4]+row[5]]) for key,row in sections(blob)}
 assert parameter_layout(records,name)==[(0,0,168),(1,168,4),(2,172,4),(3,176,8),(4,184,8),(5,192,8),(6,200,8),(7,208,8),(8,216,8)]
 print('PASS original saved gather cubin: independent GU/down plane lengths in the unchanged 224-byte ABI')
else:
 print('SKIP saved gather metadata: original asset unavailable')
