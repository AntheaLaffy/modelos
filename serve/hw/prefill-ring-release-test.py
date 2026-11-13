#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Actual host gather release survives actual native QMD chaining and profiling."""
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
typedef uint32_t u32;typedef uint64_t u64;
#include "serve/offload/prefill-share.h"
#include "serve/offload/prefill-profile.h"
int main(void){
 u32 q[96]={0},before[96];
 q[9]=11|512;q[14]=5U<<20;q[15]=0x2000;q[16]=5;q[17]=71;
 memcpy(before,q,sizeof(q));
 prefill_ring_release(q,0x1fffffff0170ULL,23);
 assert(q[9]==(11U<<16|11|512));
 assert(q[24]==0xffff0170U&&q[25]==0x1fffU&&q[26]==23&&!q[27]);
 for(u32 i=0;i<96;i++)if(i!=9&&(i<24||i>27))assert(q[i]==before[i]);
 /* The diagnostic tail's timestamp/bridge must keep this independent release. */
 u32 diagnostic[96],bridge[14];memcpy(diagnostic,q,sizeof(q));
 prefill_profile_tail(diagnostic,0x600004000ULL,bridge);
 assert(diagnostic[9]>>16==11);
 assert(!memcmp(diagnostic+24,q+24,4*sizeof(u32)));
 assert(bridge[9]==5&&bridge[10]==0x2000&&bridge[11]==71);
 assert(fwrite(q,1,sizeof(q),stdout)==sizeof(q));return 0;
}
'''
rust = r'''
use std::io::Read;
#[derive(Debug)] enum Error {Bounds,Invalid}
type Result<T> = std::result::Result<T,Error>;
'''
rust += function('fn set(') + function('pub fn chain(')
rust += r'''
fn main(){
 let mut raw=[0u8;384];std::io::stdin().read_exact(&mut raw).unwrap();
 let mut q=[0u32;96];
 for (i,v) in q.iter_mut().enumerate(){*v=u32::from_le_bytes(raw[i*4..i*4+4].try_into().unwrap());}
 let release=q[24..28].to_vec();let tail=q[15..18].to_vec();
 chain(&mut q,0x500008000).unwrap();
 assert_eq!(q[9]&1,0);assert_eq!(q[9]>>16,11);
 assert_eq!(&q[24..28],release.as_slice());
 assert_eq!(&q[15..18],tail.as_slice());
 assert_eq!(q[12],0x5000080);assert_eq!(q[10]>>16&31,23);
}
'''
with tempfile.TemporaryDirectory(prefix='modelos-ring-release-') as directory:
    d = Path(directory)
    subprocess.run(['cc', '-std=gnu11', '-Wall', '-Wextra', '-Werror', '-I', str(root),
                    '-x', 'c', '-', '-o', str(d / 'host')], input=c, text=True, check=True)
    qmd = subprocess.check_output([str(d / 'host')])
    subprocess.run(['rustc', '--edition=2021', '-o', str(d / 'chain'), '-'],
                   input=rust, text=True, check=True)
    subprocess.run([str(d / 'chain')], input=qmd, check=True)
print('PASS actual gather RELEASE1: high VA/value, native chain and profile tail preservation')
