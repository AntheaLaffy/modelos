#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Actual host gather release survives actual native QMD chaining and chain publication."""
from pathlib import Path
import subprocess
import tempfile

root = Path(__file__).resolve().parents[2]
source = (root / 'serve/gpu-native/src/launch.rs').read_text()


def function(prefix):
    start = source.index(prefix)
    opening = source.index('{', start)
    depth, end = 1, opening + 1
    while depth:
        depth += (source[end] == '{') - (source[end] == '}')
        end += 1
    return source[start:end] + '\n'


c = r'''
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
typedef uint8_t u8;typedef uint32_t u32;typedef uint64_t u64;
#include <stdbool.h>
#include "serve/gpu-native/native.h"
int main(void){
 u32 q[96]={0},before[96];
 q[9]=11|512;q[14]=5U<<20;q[15]=0x2000;q[16]=5;q[17]=71;
 memcpy(before,q,sizeof(q));
 assert(!mos_native_secondary_release(q,0x1fffffff0170ULL,23,0));
 assert(q[9]==(11U<<16|11|512));
 assert(q[24]==0xffff0170U&&q[25]==0x1fffU&&q[26]==23&&!q[27]);
 for(u32 i=0;i<96;i++)if(i!=9&&(i<24||i>27))assert(q[i]==before[i]);
 u32 timed[96];memcpy(timed,before,sizeof(timed));
 assert(!mos_native_secondary_release(timed,0x1fffffff0100ULL,1,1));
 assert(timed[9]==(9U<<16|11|512));
 assert(timed[24]==0xffff0100U && timed[25]==0x1fffU && timed[26]==1 && !timed[27]);
 for(u32 i=0;i<96;i++)if(i!=9&&(i<24||i>27))assert(timed[i]==before[i]);
 u32 saved[96];memcpy(saved,timed,sizeof(saved));
 assert(mos_native_secondary_release(timed,0x10000,1,1)==-22 && !memcmp(timed,saved,sizeof(saved)));
 assert(mos_native_secondary_release(q,0x10000,1,1)==-22); /* never overwrite gather R */
 assert(mos_native_secondary_release(0,0x10000,1,1)==-22);
 u32 invalid[96];memcpy(invalid,before,sizeof(invalid));
 assert(mos_native_secondary_release(invalid,0x10001,1,1)==-22 && !memcmp(invalid,before,sizeof(invalid)));
 assert(fwrite(q,1,sizeof(q),stdout)==sizeof(q));
 assert(fwrite(timed,1,sizeof(timed),stdout)==sizeof(timed));return 0;
}
'''
rust = r'''
use std::io::Read;
#[derive(Debug)] pub enum Error {Bounds,Invalid}
type Result<T> = std::result::Result<T,Error>;
'''
rust += function('fn set(') + function('pub fn chain(')
rust += r'''
fn main(){
 for secondary in [11,9] {
 let mut raw=[0u8;384];std::io::stdin().read_exact(&mut raw).unwrap();
 let mut q=[0u32;96];
 for (i,v) in q.iter_mut().enumerate(){*v=u32::from_le_bytes(raw[i*4..i*4+4].try_into().unwrap());}
 let release=q[24..28].to_vec();let tail=q[15..18].to_vec();
 chain(&mut q,0x500008000).unwrap();
 assert_eq!(q[9]&1,0);assert_eq!(q[9]>>16,secondary);
 assert_eq!(&q[24..28],release.as_slice());
 assert_eq!(&q[15..18],tail.as_slice());
 assert_eq!(q[12],0x5000080);assert_eq!(q[10]>>16&31,23);
 }
}
'''
with tempfile.TemporaryDirectory(prefix='modelos-ring-release-') as directory:
    d = Path(directory)
    native=d/'libnative.rlib'
    subprocess.run(['rustc','--edition=2021','--crate-name','modelos_gpu_native','--crate-type','rlib',str(root/'serve/gpu-native/src/lib.rs'),'-O','-o',str(native)],check=True)
    shim=d/'shim.rs';shim.write_text('extern crate modelos_gpu_native;\n#[no_mangle] pub extern "C" fn retain()->usize{modelos_gpu_native::ffi::mos_native_secondary_release as *const () as usize}\n')
    subprocess.run(['rustc','--edition=2021','--crate-type','cdylib',str(shim),'--extern','modelos_gpu_native='+str(native),'-o',str(d/'libnative.so')],check=True)
    subprocess.run(['cc', '-std=gnu11', '-Wall', '-Wextra', '-Werror', '-I', str(root),
                    '-x', 'c', '-', '-x','none','-L'+str(d),'-lnative','-Wl,-rpath,'+str(d),'-o', str(d / 'host')], input=c, text=True, check=True)
    qmd = subprocess.check_output([str(d / 'host')])
    subprocess.run(['rustc', '--edition=2021', '-o', str(d / 'chain'), '-'],
                   input=rust, text=True, check=True)
    subprocess.run([str(d / 'chain')], input=qmd, check=True)
print('PASS actual ring/timestamp RELEASE1: high VA/value, native chain and exact release preservation')
