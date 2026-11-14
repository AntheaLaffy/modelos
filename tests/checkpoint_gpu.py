#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Actual checkpoint transport + original Rust DMA/channel/FFI, CPU only."""
from pathlib import Path
import subprocess,tempfile,sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
ffi=(ROOT/'serve/gpu-native/src/ffi.rs').read_text()
def function(name):
    start=ffi.index('pub unsafe extern "C" fn '+name+'(')
    body=ffi.index('{',start);end=body+1;depth=1
    while depth:
        depth+=(ffi[end]=='{')-(ffi[end]=='}');end+=1
    return '#[no_mangle]\n'+ffi[start:end]
rust='''use std::{ptr,slice};
#[derive(Debug)] pub enum Error {Bounds,Invalid,Busy}
pub type Result<T> = std::result::Result<T,Error>;
fn status(r:Result<()>) ->i32 {match r {Ok(())=>0,Err(Error::Busy)=>-16,Err(Error::Bounds)=>-34,Err(Error::Invalid)=>-22}}
'''
rust+='pub mod gpu {pub(crate) use crate::{state,checkpoint_copy,state_owner,dma,channel,Error,Result};}\n'
rust+='#[path="'+str(ROOT/'os/mem/state/mod.rs')+'"] mod state;\n'
rust+='#[path="'+str(ROOT/'os/dev/gpu/checkpoint.rs')+'"] mod checkpoint_copy;\n'
rust+='#[path="'+str(ROOT/'os/dev/gpu/state_owner.rs')+'"] mod state_owner;\n'
for module in ('dma','channel'):
    rust+='#[allow(dead_code)]\n#[path="'+str(ROOT/'os/dev/gpu'/f'{module}.rs')+'"] mod '+module+';\n'
for name in ('mos_native_dma_batch_pushbuffer','mos_native_channel_init','mos_native_post','mos_native_poll'):
    code=function(name)
    if name in ('mos_native_post','mos_native_poll'):code=code.replace('fn '+name+'(', 'fn real_native_'+name.removeprefix('mos_native_')+'(')
    rust+=code+'\n'
with tempfile.TemporaryDirectory(prefix='modelos-checkpoint-copy-') as temporary:
    d=Path(temporary);(d/'native.rs').write_text(rust)
    subprocess.run(['rustc','--edition=2021','--crate-type=staticlib','-C','opt-level=1',str(d/'native.rs'),'-o',str(d/'native.a')],check=True)
    test='state_owner.c' if '--owner' in sys.argv else 'checkpoint_image.c' if '--image' in sys.argv else 'checkpoint.c'
    if '--owner' in sys.argv:
        from tools.offload.context_recorder import function_span
        source=(ROOT/'serve/offload/model.c').read_text();bodies=[]
        for name in ['joint_state_acquire','joint_state_release','joint_state_prepare','joint_state_notify','mos_strata_model_state_poll']:
            signature=('FLASH_API int ' if name.startswith('mos_') else 'static int ')+name+'('
            a,b=function_span(source,signature);bodies.append(source[a:b])
        fixture=(Path(__file__).parent/test).read_text().replace('/* ACTUAL_MODEL_ADAPTER */','\n'.join(bodies))
        (d/'owner.c').write_text(fixture);test=str(d/'owner.c')
    subprocess.run(['cc','-std=gnu11','-O1','-g','-Wall','-Wextra','-Werror','-Wno-misleading-indentation',
                    '-fsanitize=address,undefined','-Wl,--gc-sections','-I',str(Path(__file__).parent),str(Path(__file__).parent/test),
                    str(d/'native.a'),'-ldl','-lpthread','-lm','-o',str(d/'check')],check=True)
    subprocess.run([str(d/'check')],check=True)
print('PASS actual checkpoint '+('model adapter and Rust owner' if '--owner' in sys.argv else 'Data Image generation/lifetime binding' if '--image' in sys.argv else 'scatter')+
      ' + Rust DMA/channel/FFI: exact tickets, cancellation/unknown ownership; CPU only')
