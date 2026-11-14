#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Actual Flash append adapter linked to the Rust Program builder; CPU only."""
from pathlib import Path
from tests.rust_runtime import native_library, os_library
import subprocess,tempfile
ROOT=Path(__file__).resolve().parents[1]
source=(ROOT/'serve/offload/prefill.c').read_text()
def function(name):
 start=source.index('static int '+name+'(');body=source.index('{',start);end=body+1;depth=1
 while depth:
  depth+=(source[end]=='{')-(source[end]=='}');end+=1
 return source[start:end]
args=source[source.index('struct prefill_args {'):source.index('#define PA64')]
prefix=r'''
#include <assert.h>
#include <errno.h>
#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <string.h>
typedef uint8_t u8;typedef uint32_t u32;typedef uint64_t u64;
#include "serve/gpu-native/native.h"
#include "os/image/graphs.h"
#define ALIGN(n,a) (((n)+(a)-1)&~((a)-1))
#define PF_SEM_D 0
static void pr_err(const char *format,...){(void)format;}
struct object {void*cpu;u64 va,bytes;};
struct prefill_path {
 struct object tpl,stage,list,push;struct mos_native_prepared kernels[1];u64 tpl_off[1];
 struct mos_native_program_list run;struct mos_native_local local;
 u32 d_value;u64 bind_ns,launches;
};
struct joint_owner {struct prefill_path prefill;struct mos_image_graphs graphs;};
static const struct {const char *name;} mos_prefill_entries[]={{"original-entry"}};
static const struct mos_image_context fixture_context={.shared_window=0x5000000000ULL,.local_window=0x6000000000ULL};
static u64 role_now_ns(void){static u64 n;return ++n;}
'''
main=r'''
int main(void) {
 static u8 stage[8192] __attribute__((aligned(256))),template[0x380+1144];
 struct joint_owner o={0};o.graphs.context=&fixture_context;struct prefill_path*p=&o.prefill;
 p->stage=(struct object){stage,0,8192};p->tpl=(struct object){template,0,sizeof(template)};
 p->list.va=0x500000000ULL;p->push.va=0x60000a000ULL;
 p->kernels[0]=(struct mos_native_prepared){.program=0x400008000ULL,.code_bytes=8192,.registers=32,
  .constant0_bytes=sizeof(template),.parameter_base=0x380,.parameter_bytes=1144,.shared_section_bytes=16384};
 p->kernels[0].constants[0].bytes=sizeof(template);
 u64 bytes;assert(!mos_native_local_requirements(256,512,&bytes));
 p->local=(struct mos_native_local){0x700000000ULL,bytes,256,512};
 struct prefill_args args={0};u8 data[1144];memset(data,0xa5,sizeof(data));
 prefill_arg(&args,data,sizeof(data));assert(args.used==1144);
 assert(!prefill_launch(&o,0,120,2,1,256,1,1,0,&args));
 assert(p->run.used==2432 && p->run.count==1 && p->run.root==p->list.va+2048);
 assert(p->run.last==(u32*)(stage+2048));assert(!memcmp(stage+0x380,data,1144));
 u32 first[96];memcpy(first,stage+2048,sizeof(first));
 assert((first[14]&(63U<<24))==(63U<<24) && ((first[19]>>16)&3)==1);
 assert(!prefill_launch(&o,0,120,2,1,256,1,1,0,&args));
 u32*child=(u32*)(stage+4608);assert(p->run.count==2 && p->launches==2);
 assert(((u32*)(stage+2048))[9]%2==0 && child[9]%2==1);
 assert((child[14]&(63U<<24))==(15U<<24) && ((child[19]>>16)&3)==3);
 u64 used=p->run.used;struct prefill_args invalid={0};
 prefill_arg(&invalid,data,sizeof(data)+1);assert(invalid.error==-ENOSPC);
 assert(prefill_launch(&o,0,1,1,1,256,1,1,0,&invalid)==-ENOSPC);
 assert(p->run.used==used && p->run.count==2 && p->launches==2);
 struct prefill_args many={0};
 for(u32 i=0;i<65;i++){u8 value=(u8)i;prefill_arg(&many,&value,1);}
 assert(many.n==65 && many.used==65 && !many.error);
 assert(!prefill_launch(&o,0,1,1,1,256,1,1,0,&many));
 assert(p->run.count==3 && p->launches==3);
 return 0;
}
'''
with tempfile.TemporaryDirectory(prefix='modelos-program-') as temporary:
 d=Path(temporary);native=d/'libnative.rlib'
 native_library(str(native), crate_name='modelos_gpu_native')
 subprocess.run(['rustc','--edition=2021','--crate-type','cdylib',str(ROOT/'serve/gpu-native/tests/support/command_link.rs'),'--extern','modelos_gpu_native='+str(native),'-o',str(d/'libnative.so'), '-Ldependency='+str(Path(str(native)).parent), '-Cpanic=abort'],check=True)
 subprocess.run(['cc','-std=gnu11','-Wall','-Wextra','-Werror','-I',str(ROOT),'-x','c','-','-x','none','-L'+str(d),'-lnative','-Wl,-rpath,'+str(d),'-o',str(d/'check')],input=prefix+args+function('prefill_launch')+main,text=True,check=True)
 subprocess.run([str(d/'check')],check=True)
print('PASS actual Flash adapter/Rust Program ABI, original-sized arguments and immutable dependency chain')