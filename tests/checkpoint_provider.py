#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Actual model adapters -> single Rust provider/mapping/schema/frame; CPU only."""
from pathlib import Path
import subprocess,tempfile,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from tools.offload.context_recorder import function_span
from serve.image.checkpoint import encode
source=(ROOT/'serve/offload/model.c').read_text();bodies=[]
for name in ('snapshot_schema_port','snapshot_current_port','snapshot_prepare_port','snapshot_result_port','snapshot_guard_port','snapshot_observe_port','snapshot_post_port'):
    a,b=function_span(source,('static void ' if name=='snapshot_observe_port' else 'static int ')+name+'(');bodies.append(source[a:b])
rust='#![allow(dead_code,unused_imports)]\n#[derive(Debug)] pub enum Error {Bounds,Invalid,Busy}\npub type Result<T> = core::result::Result<T,Error>;\n'
for name,path in [('memory','os/mem/mod.rs'),('dma','os/dev/gpu/dma.rs'),('channel','os/dev/gpu/channel.rs'),('checkpoint_copy','os/dev/gpu/checkpoint.rs')]:
    rust+='#[path="'+str(ROOT/path)+'"] mod '+name+';\n'
rust+='pub use memory::state;\n'
rust+='pub mod gpu {pub(crate) use crate::{state,checkpoint_copy,dma,channel,Error,Result};}\n'
qsa=dict(tail=0x30000,dead=0x30180,block_position=0x30200,pooled=0x31000,max_cells=128,pooled_rows=34)
running=dict(gdn=0x10000,gdn_layer_bytes=64,gdn_layers=1,ple=0x20000,ple_bytes=144,qsa_layers=1,index_width=32,index_block=4,qsa=[qsa])
main=dict(key=0x40000,value=0x50000,key_scale=0x60000,value_scale=0x61000,pooled=0x31000,page_table=0x62000,logical_pages=2,physical_slots=2,page_size=64,kv_heads=1,head_dim=64,index_width=32,index_block=4,pooled_rows=34,layer=0,page_map_offset=0,page_map_bytes=8)
draft=dict(main,key=0x70000,value=0x80000,key_scale=0x90000,value_scale=0x91000,pooled=0,page_table=0x92000,index_width=0,index_block=0,pooled_rows=0,layer=1,page_map_offset=8)
import struct
blob=encode(dict(running=running,positional=[main,draft],page_map_bytes=16),struct.pack('<4i',1,0,0,1),128)
with tempfile.TemporaryDirectory(prefix='modelos-checkpoint-provider-') as temporary:
    d=Path(temporary);(d/'host.rs').write_text(rust);(d/'schema.bin').write_bytes(blob)
    fixture=(ROOT/'tests/checkpoint-provider.c').read_text().replace('/* ACTUAL_MODEL_ADAPTERS */','\n'.join(bodies));(d/'check.c').write_text(fixture)
    subprocess.run(['rustc','--edition=2021','--crate-type=staticlib','-C','opt-level=1',str(d/'host.rs'),'-o',str(d/'host.a')],check=True)
    subprocess.run(['cc','-std=gnu11','-O1','-g','-Wall','-Wextra','-Werror','-Wno-misleading-indentation','-fsanitize=address,undefined','-Wl,--gc-sections','-I',str(ROOT),str(d/'check.c'),str(d/'host.a'),'-ldl','-lpthread','-lm','-o',str(d/'check')],check=True)
    subprocess.run([str(d/'check'),str(d/'schema.bin')],check=True)
print('PASS actual C adapters + one Rust provider/mapped RAM/frame: no early publish, source stale, busy, schema mismatch, fresh fenced VA, immutable version, RAM/Disk roundtrip and retained pending ownership; CPU only')
