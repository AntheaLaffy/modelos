#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Actual snapshot parking ports + Rust mapped RAM/frame binding; CPU only."""
from pathlib import Path
import subprocess,tempfile,sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.offload.context_recorder import function_span
source=(ROOT/'serve/offload/model.c').read_text()
a=source.index('static const struct mos_mapped_ram_move_ports checkpoint_move_ports=');b=source.index('static int snapshot_suspend_port',a)
bodies=source[a:b]
for name in ('snapshot_suspend_port','snapshot_resume_port'):
    a,b=function_span(source,'static int '+name+'(');bodies+=source[a:b]+'\n'
rust='#![allow(dead_code,unused_imports)]\n#[derive(Debug)] pub enum Error {Bounds,Invalid,Busy}\npub type Result<T> = core::result::Result<T,Error>;\n'
for name,path in [('memory','os/mem/mod.rs'),('state','os/mem/state/mod.rs'),
                  ('dma','os/dev/gpu/dma.rs'),('channel','os/dev/gpu/channel.rs'),
                  ('checkpoint_copy','os/dev/gpu/checkpoint.rs')]:
    rust+='#[path="'+str(ROOT/path)+'"] mod '+name+';\n'
c=r"""
#include <assert.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <stdlib.h>
#include <errno.h>
typedef uint8_t u8;typedef uint32_t u32;typedef uint64_t u64;
#include "serve/offload/model.h"
#include "os/dev/disk/cache.h"
#define pr_info(...) ((void)0)
struct joint_owner {u32 load_phase,state_phase;struct {u32 phase;} execution;const void *load_raw;u64 load_raw_bytes;};
static bool joint_drafting(const struct joint_owner *o){(void)o;return false;}
/* The port supplies an already admitted immutable schema. Directory/schema
 * admission is covered by the separate actual Image encoder/Rust fixture. */
static int snapshot_schema(struct joint_owner *o,struct mos_image_text_source *s){
 if(!o||o->load_phase!=10)return -EINVAL;*s=(struct mos_image_text_source){.offset=0,.bytes=o->load_raw_bytes};return 0;
}
"""+bodies+r"""
static u8 *ram,*disk_frame;static u64 extent;static int reply,maps,unmaps,frees,leases,tier,move_reply,move_target;
static int allocate(u32 kind,u64 n,u64 align,struct mos_object_id *id){assert(kind==4&&align==4096&&!ram);ram=aligned_alloc(4096,n);assert(ram);extent=n;*id=(struct mos_object_id){9,3,7};return 0;}
static void *address(struct mos_object_id id,u64 n){assert(id.generation==7&&n==extent);return ram;}
static int location(struct mos_object_id id,u64 *p,u64 *n,u32 *tier){assert(id.generation==7);*p=(uintptr_t)ram;*n=extent;*tier=ram?0:2;return 0;}
static int free_object(struct mos_object_id id){assert(id.generation==7);frees++;free(ram);ram=NULL;return 0;}
static int acquire(u64 n,u64 align,u64 *lease,u64 *va){assert(n==extent&&align==4096);*lease=++leases;*va=0x10000000ULL*leases;return 0;}
static int release(u64 lease){assert(lease==(u64)leases);return 0;}
static int map(struct mos_object_id id,u64 va,u64 *ticket){assert(id.generation==7&&va==0x10000000ULL*leases);*ticket=91;maps++;return 0;}
static int unmap(u64 ticket){assert(ticket==91);unmaps++;reply=0;return 0;}
static int poll(u64 ticket){assert(ticket==91);return reply;}
int mos_role_cache_move_post(struct mos_object_id id,u32 target,u64 *ticket){
 assert(id.generation==7&&target!=(u32)tier);move_target=target;move_reply=0;*ticket=73;return 0;
}
int mos_role_cache_move_poll(u64 ticket,int *result){
 assert(ticket==73);if(!move_reply)return 0;
 if(move_target==2){assert(ram);disk_frame=malloc(extent);assert(disk_frame);memcpy(disk_frame,ram,extent);free(ram);ram=NULL;tier=2;}
 else{assert(disk_frame&&!ram);ram=aligned_alloc(4096,extent);assert(ram);memcpy(ram,disk_frame,extent);free(disk_frame);disk_frame=NULL;tier=0;}
 *result=0;return 1;
}
int main(void){
 struct mos_checkpoint_schema_workspace space={32,224,1504,32,2,24,6488};
 struct mos_strata_snapshot snap={.schema_bytes=32,.phase=3,.checkpoint.version={4,9,{5,6},1,0}};
 assert(!mos_checkpoint_frame_layout(&space,&snap.frame));
 const struct mos_mapped_ram_ports ports={allocate,address,location,free_object,acquire,release,map,unmap,poll};
 assert(!mos_mapped_ram_post(&snap.backing,&ports,snap.frame.bytes));reply=1;assert(mos_mapped_ram_poll(&snap.backing)==1);
 u8 schema[32];memset(schema,0xab,sizeof(schema));memcpy(ram,schema,sizeof(schema));
 memset(ram+snap.frame.payload,0x5a,space.payload_bytes);
 assert(!mos_checkpoint_frame_bind(&snap.frame,ram,snap.backing.va,snap.backing.bytes,&snap.checkpoint.copy));
 u64 old_snapshot=snap.checkpoint.copy.snapshot,old_push=snap.checkpoint.copy.io.push;
 struct mos_committed_version saved=snap.checkpoint.version;
 struct joint_owner old={.load_phase=10,.load_raw=schema,.load_raw_bytes=32};
 old.state_phase=1;assert(snapshot_suspend_port(&old,&snap,0)==-EBUSY&&!unmaps);old.state_phase=0;
 assert(!snapshot_suspend_port(&old,&snap,0)&&unmaps==1&&snap.phase==7);
 assert(!snapshot_suspend_port(&old,&snap,0)&&ram&&!frees);
 reply=1;assert(!snapshot_suspend_port(&old,&snap,0));assert(snapshot_suspend_port(&old,&snap,0)==1&&snap.phase==8);
 assert(snap.backing.va==0&&ram&&!frees);
 /* A different backend allocation, matching the held immutable schema. */
 memset(&old,0xa5,sizeof(old));struct joint_owner replacement={.load_phase=10,.load_raw=schema,.load_raw_bytes=32};
 schema[31]^=1;assert(snapshot_resume_port(&replacement,&snap)==-ESTALE&&maps==1&&snap.phase==8);schema[31]^=1;
 reply=0;assert(!snapshot_resume_port(&replacement,&snap)&&maps==2&&snap.phase==9);
 assert(snap.checkpoint.copy.snapshot==old_snapshot); /* unpublished before map fence */
 assert(!snapshot_resume_port(&replacement,&snap)&&snap.phase==9);
 reply=1;assert(snapshot_resume_port(&replacement,&snap)==1&&snap.phase==3);
 assert(snap.checkpoint.copy.snapshot!=old_snapshot&&snap.checkpoint.copy.io.push!=old_push);
 assert(!memcmp(&saved,&snap.checkpoint.version,sizeof(saved)));
 for(u32 i=0;i<space.payload_bytes;i++)assert(ram[snap.frame.payload+i]==0x5a);
 assert(!memcmp(ram,schema,sizeof(schema))&&!snap.checkpoint.copy.image&&!snap.checkpoint.copy.channel);
 /* Explicit Disk parking on the SAME provider ports. Transport is emulated;
  * production mapped.rs owns pointer invalidation, location refresh and MMU. */
 assert(!snapshot_suspend_port(&replacement,&snap,2));reply=1;
 assert(!snapshot_suspend_port(&replacement,&snap,2));
 assert(!snapshot_suspend_port(&replacement,&snap,2)&&snap.phase==10&&!snap.backing.cpu);
 assert(!snapshot_suspend_port(&replacement,&snap,2)&&ram);
 move_reply=1;assert(snapshot_suspend_port(&replacement,&snap,2)==1&&snap.phase==11&&!ram);
 assert(!memcmp(&saved,&snap.checkpoint.version,sizeof(saved)));
 assert(!snapshot_resume_port(&replacement,&snap)&&snap.phase==12&&!ram);
 assert(!snapshot_resume_port(&replacement,&snap)&&!ram);
 move_reply=1;reply=0;assert(!snapshot_resume_port(&replacement,&snap)&&snap.phase==9&&ram);
 for(u32 i=0;i<space.payload_bytes;i++)assert(ram[snap.frame.payload+i]==0x5a);
 reply=1;assert(snapshot_resume_port(&replacement,&snap)==1&&snap.phase==3);
 assert(!memcmp(&saved,&snap.checkpoint.version,sizeof(saved)));
 assert(!mos_mapped_ram_suspend(&snap.backing));reply=1;assert(!mos_mapped_ram_suspend(&snap.backing));assert(mos_mapped_ram_suspend(&snap.backing)==1);
 assert(mos_mapped_ram_retire(&snap.backing)==1&&frees==1&&!ram);
 return 0;
}
"""
with tempfile.TemporaryDirectory(prefix='modelos-checkpoint-parking-') as temporary:
    d=Path(temporary);(d/'host.rs').write_text(rust);(d/'check.c').write_text(c)
    subprocess.run(['rustc','--edition=2021','--crate-type=staticlib','-C','opt-level=1',str(d/'host.rs'),'-o',str(d/'host.a')],check=True)
    subprocess.run(['cc','-std=gnu11','-O1','-g','-Wall','-Wextra','-Werror','-Wno-misleading-indentation',
                    '-fsanitize=address,undefined','-Wl,--gc-sections','-I',str(ROOT),str(d/'check.c'),str(d/'host.a'),'-ldl','-lpthread','-lm','-o',str(d/'check')],check=True)
    subprocess.run([str(d/'check')],check=True)
print('PASS actual snapshot ports + Rust mapped RAM/frame: schema mismatch before remap, data retained across backend retirement, new VA after real fence; CPU only')
