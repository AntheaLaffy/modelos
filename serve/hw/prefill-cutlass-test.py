#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Execute actual host dispatch against captured cuBLAS serial-split ABI bytes."""
from pathlib import Path
import json
import subprocess
import tempfile

root = Path(__file__).resolve().parents[2]
source = (root/'serve/offload/prefill.c').read_text()
def function(name, kind='int'):
    start = source.index('static '+kind+' '+name+'(')
    opening = source.index('{', start)
    depth, end = 1, opening+1
    while depth:
        depth += (source[end] == '{') - (source[end] == '}')
        end += 1
    return source[start:end]+'\n'

fixtures = json.loads((root/'serve/hw/fixtures/flash-cutlass-serial.json').read_text())['entries']
prefix = r'''
#include <assert.h>
#include <errno.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <stddef.h>
typedef uint8_t u8;typedef uint32_t u32;typedef uint64_t u64;typedef int64_t s64;
#define ALIGN(x,a) (((x)+(a)-1)&~((a)-1))
#define DIV_ROUND_UP(x,y) (((x)+(y)-1)/(y))
#ifndef PF_DENSE_DISPATCH
#define PF_DENSE_DISPATCH 1
#endif
enum {MOS_PREFILL_CUTLASS_BF16_64X64,MOS_PREFILL_CUTLASS_BF16_128X64,MOS_PREFILL_CUTLASS_F16_64X64,MOS_PREFILL_CUTLASS_F16_128X64};
struct prefill_args {u8 data[1024];u32 n,used;};
#include "models/flash/weights.h"
struct prefill_path {
 struct {struct mos_flash_weights weights;} source;
 u32 units,serial_gemms;u64 gemm_semaphore_bytes;
 struct {void *cpu;u64 bytes;} stage;
 struct {u64 va;} list;struct {u64 used;} run;
};
struct joint_owner {struct prefill_path prefill;};
static const struct mos_prefill_geometry mos_prefill_geometry={.n=2560,.zv=6144};
static u8 actual[360];static u32 calls,grid[3],selected,shared;
static void prefill_arg(struct prefill_args *p,const void *v,size_t n) {assert(n==360);memcpy(p->data,v,n);}
static int prefill_launch(struct joint_owner *o,u32 k,u32 x,u32 y,u32 z,u32 bx,u32 by,u32 bz,u32 dynamic,const struct prefill_args *a) {
 assert(bx==128 && by==1 && bz==1);selected=k;shared=dynamic;
 grid[0]=x;grid[1]=y;grid[2]=z;calls++;memcpy(actual,a->data,360);
 /* Model subsequent parameter/QMD carving after the actual reservation. */
 o->prefill.run.used=ALIGN(o->prefill.run.used,256)+1024;
 return 0;
}
'''
tile_start = source.index('struct prefill_tile {')
tile_end = source.index('static void prefill_put32', tile_start)
code = prefix+source[tile_start:tile_end]+function('prefill_put32', 'void')+function('prefill_put64', 'void')+function('prefill_cutlass')
code += 'static const u8 expected[][360]={\n'+',\n'.join('{'+','.join(str(b) for b in bytes.fromhex(r['parameters_hex']))+'}' for r in fixtures)+'};\n'
code += 'static const u32 rows[]={'+','.join(str(r['dimensions'][0]) for r in fixtures)+'};\n'
code += r'''
int main(void) {
 u8 stage[16384];struct joint_owner o={0};o.prefill.source.weights.geometry=&mos_prefill_geometry;struct prefill_path *p=&o.prefill;
 p->units=170;p->stage.cpu=stage;p->stage.bytes=sizeof(stage);p->list.va=0x500000000ULL;
 if(!PF_DENSE_DISPATCH) {
  p->run.used=512;
  assert(!prefill_cutlass(&o,false,0x10000,2560,0x20000,0x30000,10240,157,10240,2560,0));
  u64 sem;memcpy(&sem,actual+48,8);
  assert(grid[2]==1 && !sem && !p->serial_gemms && !p->gemm_semaphore_bytes);
  assert(!prefill_cutlass(&o,false,0x10000,6144,0x20000,0x30000,2560,157,2560,6144,0));
  assert(selected==MOS_PREFILL_CUTLASS_F16_128X64 && shared==73728 && grid[2]==1);
  return 0;
 }
 for(u32 i=0;i<sizeof(rows)/sizeof(*rows);i++) {
  memset(stage,0xa5,sizeof(stage));p->run.used=512;p->serial_gemms=0;p->gemm_semaphore_bytes=0;
  assert(!prefill_cutlass(&o,false,0x10000,2560,0x20000,0x30000,10240,rows[i],10240,2560,0));
  u8 want[360];memcpy(want,expected[i],360);
  u64 sem=p->list.va+512,ptrs[4]={0x10000,0x20000,0x30000,0x30000};
  memcpy(want+48,&sem,8);memcpy(want+280,ptrs,32);
  /* cuBLAS leaves this documented unused padding uninitialized. */
  memset(want+260,0,4);
  assert(!memcmp(actual,want,360));
  assert(selected==MOS_PREFILL_CUTLASS_F16_128X64 && shared==73728);
  assert(grid[0]==24 && grid[1]==10 && grid[2]==2);
  assert(p->serial_gemms==1 && p->gemm_semaphore_bytes==960);
  for(u32 at=512;at<512+960;at++)assert(stage[at]==0);
  assert(stage[511]==0xa5 && stage[512+960]==0xa5);
 }
 /* Every launch owns distinct semaphore storage until the complete run fence. */
 u64 first;memcpy(&first,actual+48,8);
 assert(!prefill_cutlass(&o,false,0x10000,2560,0x20000,0x30000,10240,157,10240,2560,0));
 u64 second;memcpy(&second,actual+48,8);assert(second>first+960);
 /* No room: no launch, no reservation/counter publication. */
 u32 before=calls;p->run.used=sizeof(stage)-256;
 assert(prefill_cutlass(&o,false,0x10000,2560,0x20000,0x30000,10240,157,10240,2560,0)==-ENOSPC);
 assert(calls==before && p->run.used==sizeof(stage)-256);
 /* Larger row wave already fills the device, so keep unsplit generic path. */
 p->run.used=0;
 assert(!prefill_cutlass(&o,false,0x10000,2560,0x20000,0x30000,10240,512,10240,2560,0));
 u64 none;memcpy(&none,actual+48,8);assert(grid[2]==1 && !none);
 /* Source cuBLAS selects the existing64x64 tile for output projection. */
 assert(!prefill_cutlass(&o,false,0x10000,6144,0x20000,0x30000,2560,157,2560,6144,0));
 assert(selected==MOS_PREFILL_CUTLASS_F16_64X64 && shared==98304 && grid[0]==24 && grid[1]==5 && grid[2]==1);
 return 0;
}
'''
with tempfile.TemporaryDirectory(prefix='modelos-prefill-cutlass-') as directory:
    binary = Path(directory)/'check'
    for mode in (0, 1):
        subprocess.run(['cc', '-DPF_DENSE_DISPATCH='+str(mode), '-std=gnu11', '-Wall', '-Wextra', '-Werror', '-x', 'c', '-', '-o', str(binary)], input=code, text=True, check=True)
        subprocess.run([str(binary)], check=True)
print('PASS actual dense dispatch: captured serial-split ABI, private zeroed semaphores, capacity/fallback and output tile')
