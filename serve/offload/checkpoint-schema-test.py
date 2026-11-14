#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Actual Image encoder -> Rust state schema binding -> canonical state planner."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from serve.image.checkpoint import encode
from serve.offload.checkpoint_test_support import library

qsa=dict(tail=0x30000,dead=0x30180,block_position=0x30200,pooled=0x31000,max_cells=128,pooled_rows=34)
running=dict(gdn=0x10000,gdn_layer_bytes=64,gdn_layers=1,ple=0x20000,ple_bytes=144,
             qsa_layers=1,index_width=32,index_block=4,qsa=[qsa])
main=dict(key=0x40000,value=0x50000,key_scale=0x60000,value_scale=0x61000,pooled=0x31000,page_table=0x62000,
          logical_pages=2,physical_slots=2,page_size=64,kv_heads=1,head_dim=64,
          index_width=32,index_block=4,pooled_rows=34,layer=0,page_map_offset=0,page_map_bytes=8)
draft=dict(main,key=0x70000,value=0x80000,key_scale=0x90000,value_scale=0x91000,pooled=0,
           page_table=0x92000,index_width=0,index_block=0,pooled_rows=0,layer=1,page_map_offset=8)
import struct
layout=dict(running=running,positional=[main,draft],page_map_bytes=16)
blob=encode(layout,struct.pack("<4i",1,0,0,1),128)
initial=encode(dict(running=running,positional=[],page_map_bytes=0),b"",128)
C=r"""
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "os/mem/state/checkpoint.h"
static unsigned char *read_file(const char *path,size_t *n){
 FILE*f=fopen(path,"rb");assert(f);assert(!fseek(f,0,SEEK_END));long size=ftell(f);assert(size>0);rewind(f);
 unsigned char *p=malloc(size);assert(p);assert(fread(p,size,1,f)==1);fclose(f);*n=size;return p;
}
int main(int argc,char **argv){
 assert(argc==3);size_t n;unsigned char *raw=read_file(argv[1],&n);
 struct mos_checkpoint_schema_info info={0};assert(sizeof(info)==24&&sizeof(struct mos_checkpoint_q8)==96);
 assert(!mos_checkpoint_schema_info(raw,n,&info));
 assert(info.context==128&&info.qsa_count==1&&info.positional_count==2&&info.bytes==n);
 struct mos_checkpoint_schema_workspace space;
 assert(sizeof(space)==48&&!mos_checkpoint_schema_workspace(raw,n,123,0,&space));
 assert(space.q8==128&&space.regions==128+2*sizeof(struct mos_checkpoint_q8));
 assert(space.region_capacity==5&&space.positional_capacity==2);
 assert(space.bytes==space.regions+5*sizeof(struct mos_checkpoint_region));
 struct mos_checkpoint_schema_workspace unchanged_space=space;
 assert(mos_checkpoint_schema_workspace(raw,n,UINT64_MAX,0,&space)==-22&&!memcmp(&space,&unchanged_space,sizeof(space)));
 assert(!mos_checkpoint_schema_workspace(raw,n,0,128,&space));
 assert(space.region_capacity==22&&space.positional_capacity==2&&space.map_bytes==16&&space.payload_bytes==38612);
 assert(space.bytes==2*sizeof(struct mos_checkpoint_q8)+22*sizeof(struct mos_checkpoint_region));
 struct mos_checkpoint_schema_workspace complete_space=space;
 assert(mos_checkpoint_schema_workspace(raw,n,0,129,&space)==-22&&!memcmp(&space,&complete_space,sizeof(space)));
 assert(!mos_checkpoint_schema_workspace(raw,n,0,1,&space)&&space.region_capacity==13&&space.payload_bytes==17620);
 uint32_t q8_offset,page_size,zero=0;memcpy(&q8_offset,raw+80,4);memcpy(&page_size,raw+q8_offset+52,4);
 struct mos_checkpoint_schema_workspace before_bad=space;memcpy(raw+q8_offset+52,&zero,4);
 assert(mos_checkpoint_schema_workspace(raw,n,0,1,&space)==-22&&!memcmp(&space,&before_bad,sizeof(space)));
 memcpy(raw+q8_offset+52,&page_size,4);
 struct mos_checkpoint_q8 scratch[2];struct mos_checkpoint_layout layout;
 assert(!mos_checkpoint_schema_bind(raw,n,scratch,2,&layout));
 assert(layout.running.qsa==(void*)(raw+96));
 assert(layout.positional_count==2&&scratch[0].page_table[0]==1&&scratch[0].page_table[1]==0);
 assert(!scratch[1].pooled&&!scratch[1].index_width);
 assert(scratch[0].page_table_va==0x62000&&scratch[1].page_table_va==0x92000);
 struct mos_checkpoint_region map_regions[2];unsigned map_count=0;uint64_t map_bytes=0;
 /* Planning a readback cannot rely on the CPU map it is meant to obtain. */
 scratch[0].page_table=scratch[1].page_table=NULL;
 assert(!mos_checkpoint_map_plan(&layout,map_regions,2,&map_count,&map_bytes));
 assert(map_count==2&&map_bytes==16&&map_regions[0].address==0x62000);
 assert(map_regions[0].offset==0&&map_regions[1].offset==8&&map_regions[1].address==0x92000);
 assert(map_regions[1].role==MOS_CHECKPOINT_PAGE_TABLE&&!map_regions[1].mirror);
 struct mos_checkpoint_region old_maps[2];memcpy(old_maps,map_regions,sizeof(old_maps));
 map_count=71;map_bytes=72;uint64_t source_va=scratch[1].page_table_va;scratch[1].page_table_va=0;
 assert(mos_checkpoint_map_plan(&layout,map_regions,2,&map_count,&map_bytes)==-22);
 scratch[1].page_table_va=source_va;
 assert(mos_checkpoint_map_plan(&layout,map_regions,1,&map_count,&map_bytes)==-28);
 assert(mos_checkpoint_map_plan(&layout,(void *)scratch,2,&map_count,&map_bytes)==-22);
 assert(map_count==71&&map_bytes==72&&!memcmp(old_maps,map_regions,sizeof(old_maps)));
 int readback[5]={0,1,1,0,99};struct mos_checkpoint_q8 live_q8[2];
 struct mos_checkpoint_layout current,untouched;memset(&current,0x5a,sizeof(current));untouched=current;
 assert(mos_checkpoint_maps_bind(&layout,readback,15,live_q8,2,&current)==-22);
 assert(mos_checkpoint_maps_bind(&layout,(char *)readback+1,16,live_q8,2,&current)==-22);
 assert(mos_checkpoint_maps_bind(&layout,readback,sizeof(readback),live_q8,1,&current)==-28);
 assert(!memcmp(&current,&untouched,sizeof(current)));
 assert(!mos_checkpoint_maps_bind(&layout,readback,sizeof(readback),live_q8,2,&current));
 assert(current.positional==live_q8&&live_q8[0].page_table==readback&&live_q8[1].page_table==readback+2);
 assert(live_q8[1].page_table_va==0x92000&&!scratch[0].page_table&&!scratch[1].page_table);
 assert(mos_checkpoint_maps_bind(&layout,readback,sizeof(readback),live_q8,2,(void *)live_q8)==-22);
 assert(!mos_checkpoint_maps_bind(&current,readback,sizeof(readback),live_q8,2,&current));

 assert(!mos_checkpoint_schema_bind(raw,n,scratch,2,&layout));
 int initial_copy[4]={1,0,0,1};struct mos_checkpoint_q8 verified[2];
 struct mos_checkpoint_layout verified_layout,original_layout;memset(&verified_layout,0x5a,sizeof(verified_layout));original_layout=verified_layout;
 initial_copy[0]=0;
 assert(mos_checkpoint_initial_maps_bind(&layout,initial_copy,sizeof(initial_copy),verified,2,&verified_layout)==-5);
 assert(!memcmp(&verified_layout,&original_layout,sizeof(verified_layout)));initial_copy[0]=1;
 assert(mos_checkpoint_initial_maps_bind(&layout,scratch[0].page_table,16,verified,2,&verified_layout)==-22);
 assert(!mos_checkpoint_initial_maps_bind(&layout,initial_copy,sizeof(initial_copy),verified,2,&verified_layout));
 assert(verified[0].page_table==initial_copy&&verified[1].page_table==initial_copy+2);
 /* Version1 is historical data, never silently decoded as the new pool ABI. */
 uint32_t *version=(void *)(raw+8);*version=1;
 assert(mos_checkpoint_schema_bind(raw,n,scratch,2,&layout)==-22);*version=2;
 assert(!mos_checkpoint_schema_bind(raw,n,scratch,2,&layout));

 unsigned regions=0;uint64_t bytes=0;
 assert(!mos_checkpoint_state_plan(&layout,65,NULL,0,&regions,&bytes)&&regions&&bytes);
 /* Provider plans require current maps, distinct from frozen Image bytes.
  * Saved logical offsets survive a different physical mapping at restore. */
 const int *initial_map=scratch[0].page_table;
 int live_main[2]={0,1},live_draft[2]={1,0};
 struct mos_checkpoint_live_map live[2]={{live_main,2,0},{live_draft,2,0}};
 struct mos_checkpoint_region provider_plan[32];unsigned provider_count=0;uint64_t provider_bytes=0;
 assert(!mos_checkpoint_schema_plan(raw,n,scratch,2,live,2,65,provider_plan,32,&provider_count,&provider_bytes));
 assert(provider_plan[5].address==0x40000&&provider_plan[5].bytes==8192);
 assert(provider_plan[10].address==0x71000&&provider_bytes==bytes);
 unsigned got=0;uint64_t payload=0;
 assert(!mos_checkpoint_schema_plan(raw,n,scratch,2,NULL,0,0,NULL,0,&got,&payload)&&got==5);
 provider_count=77;provider_bytes=88;
 struct mos_checkpoint_region before[32];memcpy(before,provider_plan,sizeof(before));
 assert(mos_checkpoint_schema_plan(raw,n,scratch,2,NULL,0,65,provider_plan,32,&provider_count,&provider_bytes)==-22);
 live[0].pages=initial_map;
 assert(mos_checkpoint_schema_plan(raw,n,scratch,2,live,2,65,provider_plan,32,&provider_count,&provider_bytes)==-22);
 live[0].pages=live_main;live_main[1]=0;
 assert(mos_checkpoint_schema_plan(raw,n,scratch,2,live,2,65,provider_plan,32,&provider_count,&provider_bytes)==-22);
 live_main[1]=1;live[1].count=1;
 assert(mos_checkpoint_schema_plan(raw,n,scratch,2,live,2,65,provider_plan,32,&provider_count,&provider_bytes)==-22);
 live[1].count=2;
 assert(mos_checkpoint_schema_plan(raw,n,scratch,2,live,2,129,provider_plan,32,&provider_count,&provider_bytes)==-22);
 assert(mos_checkpoint_schema_plan(raw,n,scratch,2,live,2,0,provider_plan,32,&provider_count,&provider_bytes)==-22);
 assert(mos_checkpoint_schema_plan(raw,n,scratch,2,live,2,65,provider_plan,4,&provider_count,&provider_bytes)==-28);
 assert(provider_count==77&&provider_bytes==88&&!memcmp(before,provider_plan,sizeof(before)));
 assert(mos_checkpoint_schema_plan(raw,n,scratch,2,live,2,65,provider_plan,32,&live[0].count,&provider_bytes)==-22&&live[0].count==2);
 assert(!mos_checkpoint_schema_bind(raw,n,scratch,2,&layout)); /* original-source admission remains immutable */
 struct mos_checkpoint_layout out,unchanged;memset(&out,0x5a,sizeof(out));unchanged=out;
 assert(mos_checkpoint_schema_bind(raw,n,scratch,1,&out)==-28&&!memcmp(&out,&unchanged,sizeof(out)));
 int32_t *pages=(int32_t *)scratch[0].page_table;int32_t saved=pages[0];pages[0]=3;
 assert(mos_checkpoint_schema_bind(raw,n,scratch,2,&out)==-22&&!memcmp(&out,&unchanged,sizeof(out)));pages[0]=saved;
 assert(mos_checkpoint_schema_bind(raw,n,(void*)raw,2,&out)==-22&&!memcmp(&out,&unchanged,sizeof(out)));
 assert(mos_checkpoint_schema_info(raw+1,n-1,&info)==-22);
 uint32_t *offset=(void*)(raw+72);uint32_t old=*offset;*offset=0xfffffff8;
 assert(mos_checkpoint_schema_bind(raw,n,scratch,2,&out)==-22&&!memcmp(&out,&unchanged,sizeof(out)));*offset=old;
 assert(mos_checkpoint_schema_info(raw,n-1,&info)==-22);
 free(raw);raw=read_file(argv[2],&n);
 assert(!mos_checkpoint_schema_info(raw,n,&info)&&!info.positional_count);
 assert(!mos_checkpoint_schema_bind(raw,n,NULL,0,&layout)&&!layout.positional_count);
 assert(!mos_checkpoint_state_plan(&layout,0,NULL,0,&regions,&bytes)&&regions==5);
 free(raw);return 0;
}
"""
with tempfile.TemporaryDirectory(prefix="modelos-checkpoint-schema-") as temporary:
 d=Path(temporary);(d/"full.bin").write_bytes(blob);(d/"initial.bin").write_bytes(initial);(d/"check.c").write_text(C)
 archive=library(d)
 subprocess.run(["cc","-std=gnu11","-Wall","-Wextra","-Werror","-I",str(ROOT),str(d/"check.c"),archive,
                 "-ldl","-lpthread","-lm","-o",str(d/"check")],check=True)
 subprocess.run([str(d/"check"),str(d/"full.bin"),str(d/"initial.bin")],check=True)
print("PASS actual encoder/Rust schema/C ABI/state planner; initial/full views, nonidentity maps and unpublished failures")
