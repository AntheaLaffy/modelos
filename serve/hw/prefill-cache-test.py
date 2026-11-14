#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Check host cache policy against actual native QMD and root packet encoders."""
from pathlib import Path
import subprocess
import tempfile

root = Path(__file__).resolve().parents[2]
rust = r'''
use std::io::Write;
#[derive(Debug)] pub enum Error {Bounds,Invalid,Unsupported}
pub type Result<T> = std::result::Result<T,Error>;
pub struct LocalStorage {pub bytes_per_thread:u32}
impl LocalStorage {pub fn layout(&self)->Result<()> {Ok(())}}
#[allow(dead_code)]
#[path="NATIVE_LAUNCH_PATH"] mod launch;
fn main() {
 let mut constants=[launch::ConstantBank::default();8];
 constants[0]=launch::ConstantBank{address:0x500004000,bytes:1024};
 let l=launch::Launch{program:0x400008000,code_bytes:8192,registers:32,
  shared_bytes:16384,local_bytes:0,grid:[120,2,1],block:[256,1,1],constants,
  release_address:0x60000a000,release_value:91};
 let q=launch::qmd(&l).unwrap();let w=launch::pushbuffer(0x50000c000).unwrap();
 for x in q.iter().chain(w.iter()) {std::io::stdout().write_all(&x.to_le_bytes()).unwrap();}
}
'''.replace('NATIVE_LAUNCH_PATH', str(root/'serve/gpu-native/src/launch.rs'))
c = r'''
#include <assert.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>
typedef uint32_t u32;typedef uint64_t u64;
#include "serve/offload/prefill-cache.h"
#include "serve/offload/prefill-share.h"
int main(void) {
 u32 original[104],actual[104];assert(fread(original,4,104,stdin)==104);
 /* Real generated QMD has all refreshes; packet carries global021c/1011. */
 assert((original[14]&(63U<<24))==(63U<<24));
 assert(original[98]==(0x20012000U|(0x21c/4)) && original[99]==0x1011);
 prefill_ring_release(original,0x60000b170,123); /* retain independent reader too */
 for(u32 first=0;first<2;first++){
  memcpy(actual,original,sizeof(actual));
  prefill_cache_qmd(actual,first);prefill_cache_root(actual+96,first);
  for(u32 i=0;i<104;i++){
   u32 want=original[i];
   if(!first&&i==14)want&=~((1U<<28)|(1U<<29));
   if(!first&&i==19)want=(want&~(3U<<16))|(3U<<16);
   if(!first&&i==99)want&=~0x1001U;
   assert(actual[i]==want);
  }
  assert((actual[14]&(15U<<24))==(15U<<24)); /* texture/shader data */
  assert(actual[9]==original[9]); /* both FE SYS releases, R/D */
  assert((actual[19]&~(3U<<16))==(original[19]&~(3U<<16)));
  assert(((actual[19]>>16)&3)==(first?1U:3U)); /* first SYS, later device L1 */
  assert(!memcmp(actual+24,original+24,4*sizeof(u32)));
  assert(actual[99]==(first?0x1011U:0x10U));
 }
 /* A next run is always first again: retain exactly the fresh full packet. */
 memcpy(actual,original,sizeof(actual));prefill_cache_qmd(actual,true);prefill_cache_root(actual+96,true);
 assert(!memcmp(actual,original,sizeof(actual)));
 return 0;
}
'''
with tempfile.TemporaryDirectory(prefix='modelos-prefill-cache-') as directory:
    d = Path(directory)
    subprocess.run(['rustc', '--edition=2021', '-o', str(d/'encode'), '-'],
                   input=rust, text=True, check=True)
    encoded = subprocess.check_output([str(d/'encode')])
    subprocess.run(['cc', '-std=gnu11', '-Wall', '-Wextra', '-Werror', '-I', str(root),
                    '-x', 'c', '-', '-o', str(d/'check')], input=c, text=True, check=True)
    subprocess.run([str(d/'check')], input=encoded, check=True)
print('PASS actual native encoders + host policy: first global refresh, later immutable code/CB reuse, DATA/FE_SYS/R/D unchanged; later roots use device CWD')
