#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Host parallel GEMM/reduce ABI against captured bytes, plus actual call ordering."""
from pathlib import Path
import json
import struct
import subprocess
import tempfile

root=Path(__file__).resolve().parents[2]
data=json.loads((root/'serve/hw/fixtures/flash-cutlass-parallel.json').read_text())
source=(root/'serve/offload/prefill.c').read_text()
def function(name,kind):
    start=source.index('static '+kind+' '+name+'(');opening=source.index('{',start);depth,end=1,opening+1
    while depth:
        depth+=(source[end]=='{')-(source[end]=='}');end+=1
    return source[start:end]+'\n'
prefix=r'''
#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include <stddef.h>
typedef uint8_t u8;typedef uint32_t u32;typedef uint64_t u64;typedef int64_t s64;
#define ALIGN(x,a) (((x)+(a)-1)&~((a)-1))
#define DIV_ROUND_UP(x,y) (((x)+(y)-1)/(y))
#define MOS_PREFILL_PARALLEL_GEMM 1
#include "serve/offload/prefill-gemm.h"
enum {MOS_PREFILL_CUTLASS_BF16_64X64_K32,MOS_PREFILL_CUTLASS_F16_64X64_K32,
 MOS_PREFILL_CUTLASS_BF16_64X64,MOS_PREFILL_CUTLASS_F16_64X64,MOS_PREFILL_CUTLASS_SPLIT_REDUCE};
struct prefill_args {u8 data[1024];u32 used;};
struct prefill_path {
 struct {void *cpu;u64 bytes;} stage;struct {u64 va;} list;struct {u64 used;} run;
 struct {u64 gemm_partials;} buf;
 u64 gemm_partial_bytes,gemm_partial_output_bytes;u32 parallel_gemms;
};
struct joint_owner {struct prefill_path prefill;};
static u32 calls,kernels[4],grids[4][3],blocks[4][3];static u8 args[4][360];
static void prefill_arg(struct prefill_args *a,const void *p,size_t bytes){memcpy(a->data,p,bytes);a->used=bytes;}
static int prefill_launch(struct joint_owner *o,u32 k,u32 x,u32 y,u32 z,u32 bx,u32 by,u32 bz,u32 shared,const struct prefill_args *a){
 assert(calls<4);kernels[calls]=k;grids[calls][0]=x;grids[calls][1]=y;grids[calls][2]=z;
 blocks[calls][0]=bx;blocks[calls][1]=by;blocks[calls][2]=bz;
 assert(shared==(k==MOS_PREFILL_CUTLASS_SPLIT_REDUCE?0:81920));
 memcpy(args[calls++],a->data,a->used);o->prefill.run.used=ALIGN(o->prefill.run.used,256)+1024;return 0;
}
static int prefill_cutlass(struct joint_owner *o,bool bf,u64 x,u32 ldx,u64 w,u64 y,u32 ldy,u32 m,u32 n,u32 k,u32 beta){
 (void)o;(void)bf;(void)x;(void)ldx;(void)w;(void)y;(void)ldy;(void)m;(void)n;(void)k;(void)beta;return 17;
}
'''
def array(rows,width):
    return '{\n'+',\n'.join('{'+','.join(str(b) for b in bytes.fromhex(r['parameters_hex']))+'}' for r in rows)+'\n}'
code=prefix+function('prefill_put32','void')+function('prefill_gemm','int')
code+='static const u8 gemms[][360]='+array(data['gemms'],360)+';\n'
code+='static const u8 reductions[][224]='+array(data['reductions'],224)+';\n'
bf16_names={
 '_ZN7cutlass7Kernel2I57cutlass_80_tensorop_s16816gemm_bf16_64x64_32x10_tn_align8EEvNT_6ParamsE',
 '_ZN7cutlass7Kernel2I56cutlass_80_tensorop_s16816gemm_bf16_64x64_64x6_tn_align8EEvNT_6ParamsE'}
code+='static const bool bf16[]={'+','.join('true' if r['name'] in bf16_names else 'false' for r in data['gemms'])+'};\n'
code+=r'''
static u32 u32at(const u8 *p,u32 at){u32 n;memcpy(&n,p+at,4);return n;}
static u64 u64at(const u8 *p,u32 at){u64 n;memcpy(&n,p+at,8);return n;}
int main(void){
 (void)prefill_put32;(void)prefill_launch;(void)prefill_arg;
 for(u32 i=0;i<sizeof(gemms)/sizeof(*gemms);i++){
  const u8 *ref=gemms[i];u32 m=u32at(ref,0),n=u32at(ref,4),k=u32at(ref,8);
  struct prefill_parallel_shape shape;assert(prefill_parallel_shape(bf16[i],m,n,k,&shape));u8 actual[360],want[360];
  prefill_parallel_params(actual,&shape,m,n,k,u64at(ref,56),u64at(ref,120)/4,0x10000,0x20000,0x30000,0x40000);
  memcpy(want,ref,360);memset(want+260,0,4);
  u64 pointers[4]={0x10000,0x20000,0x30000,0x40000};memcpy(want+280,pointers,32);
  assert(!memcmp(actual,want,360));
 }
 for(u32 i=0;i<sizeof(reductions)/sizeof(*reductions);i++){
  const u8 *ref=reductions[i];u8 actual[224],want[224];
  prefill_reduce_params(actual,u32at(ref,12),u32at(ref,8),u32at(ref,20),u32at(ref,40),u32at(ref,4)!=0,0x40000,0x30000,0x50000);
  memcpy(want,ref,224);u64 pointers[6]={0x40000,0x30000,0x30000,0x30000,0x50000,0x50004};memcpy(want+64,pointers,48);
  assert(!memcmp(actual,want,224));
 }
 struct prefill_parallel_shape missing;assert(!prefill_parallel_shape(true,157,17,31,&missing));
 u8 stage[16384]={0};struct joint_owner o={0};struct prefill_path *p=&o.prefill;
 p->stage.cpu=stage;p->stage.bytes=sizeof(stage);p->list.va=0x500000000ULL;
 p->buf.gemm_partials=0x600000000ULL;p->gemm_partial_bytes=8ULL<<20;p->run.used=512;
#if MOS_PREFILL_PARALLEL_DISPATCH
 assert(!prefill_gemm(&o,true,0x10000,10240,0x20000,0x30000,320,157,320,10240,0));
 assert(calls==2&&kernels[0]==MOS_PREFILL_CUTLASS_BF16_64X64_K32&&kernels[1]==MOS_PREFILL_CUTLASS_SPLIT_REDUCE);
 assert(grids[0][0]==12&&grids[0][1]==2&&grids[0][2]==11);
 assert(grids[1][0]==10&&grids[1][1]==10&&grids[1][2]==1&&blocks[1][0]==32&&blocks[1][1]==16);
 assert(u64at(args[0],304)==p->buf.gemm_partials&&u64at(args[1],64)==p->buf.gemm_partials);
 u64 coeff=u64at(args[1],96)-p->list.va;assert(u32at(stage,coeff)==0x3f800000&&u32at(stage,coeff+4)==0);
 assert(!prefill_gemm(&o,true,0x10000,10240,0x20000,0x30000,320,157,320,10240,1));
 assert(calls==4&&u32at(args[2],252)==0&&u32at(args[3],4)==0x3f800000);
 assert(p->parallel_gemms==2&&p->gemm_partial_output_bytes==2ULL*157*320*11*4);
 /* Capacity errors happen before any producer launch. Unsupported shape falls back. */
 calls=0;p->gemm_partial_bytes=1;
 assert(prefill_gemm(&o,true,0x10000,10240,0x20000,0x30000,320,157,320,10240,0)==-ENOSPC&&calls==0);
 assert(prefill_gemm(&o,true,0x10000,10240,0x20000,0x30000,320,157,256,10240,0)==17&&calls==0);
 assert(prefill_gemm(&o,true,0x10000,10240,0x20000,0x30000,320,512,320,10240,0)==17&&calls==0);
#else
 /* Capability is present, but the production default sends this exact
  * previously-parallel shape to the direct path, including beta1. */
 assert(prefill_gemm(&o,true,0x10000,10240,0x20000,0x30000,320,157,320,10240,0)==17);
 assert(prefill_gemm(&o,true,0x10000,10240,0x20000,0x30000,320,157,320,10240,1)==17);
 assert(!calls && !p->parallel_gemms && !p->gemm_partial_output_bytes && p->run.used==512);
 for(u32 i=0;i<sizeof(stage);i++)assert(!stage[i]);
#endif
 return 0;
}
'''
with tempfile.TemporaryDirectory(prefix='modelos-prefill-parallel-') as directory:
    binary=Path(directory)/'check'
    for enabled in (False,True):
        flags=['-DMOS_PREFILL_PARALLEL_DISPATCH=1'] if enabled else []
        subprocess.run(['cc',*flags,'-std=gnu11','-Wall','-Wextra','-Werror','-I',str(root),'-x','c','-','-o',str(binary)],input=code,text=True,check=True)
        subprocess.run([str(binary)],check=True)
print('PASS production direct fallback + retained parallel host ABI:20 captured GEMMs,45 reducers, actual producer->reduce ordering, beta and lifetime/capacity')
