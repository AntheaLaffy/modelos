#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Actual Image producer/decoder -> provider header -> Memory checkpoint ABI."""
from pathlib import Path
import subprocess
import sys
import tempfile
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from serve.image.checkpoint import initial
from serve.image.test_flash_descriptor import encode,programs,tensors
state=dict(gdn_state=0x10000,gdn_conv=0x10020,gdn_layer_floats=16,ple_history=0x20000,
           qsa=[dict(idx_tail=0x30000,idx_dead=0x30180,idx_block_pos=0x30200,idx_pooled=0x31000,max_cells=128)])
schema=initial(state,dict(layers=2,n=4,hc=1,idx_dim=32),128)
def image(checkpoint,blob=schema):
    return blob+encode(payload_bytes=len(blob),name="Flash",context=128,vocab=100,
        programs=programs(),data=tensors(0x7000000000),controls=tensors(0x7100000000,1),
        state=checkpoint)
C=r"""
#include <assert.h>
#include <errno.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef uint8_t u8;typedef uint32_t u32;typedef uint64_t u64;
#include "os/image/image.h"
#include "os/image/checkpoint.h"
#define ARRAY_SIZE(a) (sizeof(a)/sizeof((a)[0]))
struct joint_owner {
 const void *load_raw;u64 load_raw_bytes;
 struct mos_model_description description;
 struct mos_checkpoint_region *state_regions;u32 state_regions_capacity,state_regions_count;u64 state_payload_bytes;
 struct mos_checkpoint_q8 *state_q8;u32 state_q8_capacity;
 struct mos_checkpoint_layout state_layout;
 struct {void *cpu;u64 va;} frame;
 u64 state_copies_offset,state_copies,state_command_offset,release_offset,copy_release_offset;
 struct mos_checkpoint_state_copy state_move;struct mos_data_image *load_data;
 struct mos_native_channel channel;struct {u64 va,bytes;} state_base;
};
#include "serve/offload/state-image.h"
static void *read_file(const char *path,u64 *n){
 FILE*f=fopen(path,"rb");assert(f);assert(!fseek(f,0,SEEK_END));*n=ftell(f);rewind(f);
 void*p=malloc(*n);assert(p&&fread(p,*n,1,f)==1);fclose(f);return p;
}
int main(int argc,char**argv){
 assert(argc==4);struct joint_owner owner={0};owner.description.context=128;
 struct mos_checkpoint_region regions[5];owner.state_regions=regions;owner.state_regions_capacity=5;
 owner.load_raw=read_file(argv[1],&owner.load_raw_bytes);
 assert(!joint_state_schema(&owner)&&owner.state_regions_count==5);
 assert(owner.state_regions[0].address==0x10000&&owner.state_regions[0].bytes==64);
 assert(owner.state_regions[1].address==0x20000&&owner.state_regions[1].bytes==144);
 assert(owner.state_regions[3].mirror==0x31000);
 u64 map_bytes=99;assert(!joint_state_maps_plan(&owner,&map_bytes)&&!map_bytes&&!owner.state_regions_count);
 assert(!joint_state_schema(&owner)&&owner.state_regions_count==5);
 assert(!mos_checkpoint_maps_bind(&owner.state_layout,NULL,0,NULL,0,&owner.state_layout));
 assert(!owner.state_layout.positional_count);
 assert(!mos_checkpoint_initial_maps_bind(&owner.state_layout,NULL,0,NULL,0,&owner.state_layout));

 owner.description.context=129;owner.state_regions_count=91;owner.state_payload_bytes=92;
 assert(joint_state_schema(&owner)==-EINVAL&&owner.state_regions_count==91&&owner.state_payload_bytes==92);
 owner.description.context=128;
 unsigned char *raw=(void*)owner.load_raw;raw[0]='X';
 assert(joint_state_schema(&owner)==-EINVAL&&owner.state_regions_count==91);
 free(raw);owner.load_raw=read_file(argv[2],&owner.load_raw_bytes);
 assert(joint_state_schema(&owner)==-ENODATA&&owner.state_regions_count==91);
 free((void*)owner.load_raw);owner.load_raw=read_file(argv[3],&owner.load_raw_bytes);
 struct mos_checkpoint_q8 scratch[2];owner.state_q8=scratch;owner.state_q8_capacity=2;
 assert(!joint_state_schema(&owner)&&owner.state_regions_count==5);
 assert(scratch[0].page_table[0]==1&&scratch[0].page_table[1]==0);
 assert(scratch[1].layer==1&&!scratch[1].pooled);
 assert(!joint_state_maps_plan(&owner,&map_bytes)&&map_bytes==16&&owner.state_regions_count==2);
 assert(owner.state_regions[0].address==0x62000&&owner.state_regions[1].address==0x92000);
 int current_pages[4]={0,1,1,0};
 /* Activation's real CE fence precedes this same metadata publication. */
 assert(!joint_state_schema(&owner)&&owner.state_regions_count==5);
 assert(!mos_checkpoint_maps_bind(&owner.state_layout,current_pages,sizeof(current_pages),scratch,2,&owner.state_layout));
 assert(scratch[0].page_table==current_pages&&scratch[1].page_table==current_pages+2);
 u32 count=0;u64 bytes=0;
 assert(!mos_checkpoint_state_plan(&owner.state_layout,65,NULL,0,&count,&bytes)&&count&&bytes);

 free((void*)owner.load_raw);return 0;
}
"""
with tempfile.TemporaryDirectory(prefix="modelos-state-image-") as temporary:
    d=Path(temporary)
    (d/"full.bin").write_bytes(image(dict(offset=0,bytes=len(schema))))
    (d/"missing.bin").write_bytes(image(None));(d/"check.c").write_text(C)
    from serve.image.test_checkpoint import inputs
    profile,geometry,source,_,_=inputs(d)
    full=initial(profile,geometry,128,layout=d/"layout.json",source=source)
    (d/"positional.bin").write_bytes(image(dict(offset=0,bytes=len(full)),full))
    modules={"image":"os/image/mod.rs","memory":"os/mem/mod.rs","models":"models/mod.rs",
             "state":"os/mem/state/mod.rs"}
    (d/"host.rs").write_text("\n".join('#[path="'+str(ROOT/path)+'"] mod '+name+';' for name,path in modules.items()))
    subprocess.run(["rustc","--edition=2021","--crate-type=staticlib","-Awarnings","-Copt-level=1",
                    str(d/"host.rs"),"-o",str(d/"host.a")],check=True)
    subprocess.run(["cc","-std=gnu11","-Wall","-Wextra","-Werror","-Wno-unused-function",
                    "-ffunction-sections","-fdata-sections","-I",str(ROOT),str(d/"check.c"),str(d/"host.a"),
                    "-Wl,--gc-sections","-ldl","-lpthread","-lm","-o",str(d/"check")],check=True)
    subprocess.run([str(d/"check"),str(d/"full.bin"),str(d/"missing.bin"),str(d/"positional.bin")],check=True)
print("PASS actual Image->provider->Memory initial/full-schema binding; nonidentity maps, missing/context/corruption unpublished")
