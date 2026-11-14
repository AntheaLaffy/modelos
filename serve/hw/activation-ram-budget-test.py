#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Execute the real whole-Image RAM budget against streamed and legacy sources."""
from pathlib import Path
import subprocess
import tempfile

root=Path(__file__).resolve().parents[2]
source=(root/'serve/platform/image.c').read_text()
start=source.index('static u64 role_image_activation_ram_bytes(')
opening=source.index('{',start);depth,end=1,opening+1
while depth:
    depth+=(source[end]=='{')-(source[end]=='}');end+=1
actual=source[start:end]
prefix=r'''
#include <assert.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
typedef uint64_t u64;
#define ALIGN(n,a) (((n)+(a)-1)&~((u64)(a)-1))
#include "serve/platform/model-disk.h"
struct segment {unsigned kind,reserved,crc32;u64 physical,sector,bytes;};
static struct {unsigned version,segments;struct segment segment[8];} image;
static bool unloaded[8],unmaterialized[8];
static int mos_offload_image_location(unsigned slot,u64 *address,u64 *bytes){
 *address=0;*bytes=image.segment[slot].bytes;return unloaded[slot];
}
static int mos_offload_image_target(unsigned slot,u64 *address,u64 *bytes){
 *address=0;*bytes=image.segment[slot].bytes;return unmaterialized[slot];
}
'''
main=r'''
int main(void){
 image.version=2;image.segments=8;
 memset(unloaded,1,sizeof(unloaded));memset(unmaterialized,1,sizeof(unmaterialized));
 image.segment[0]=(struct segment){.kind=6,.reserved=1,.bytes=1381466112ULL};
 image.segment[1]=(struct segment){.kind=6,.reserved=2,.bytes=16453160960ULL};
 /* Exact two external disk sizes from the failed guest must not reserve17.83GB RAM. */
 assert(image.segment[0].bytes+image.segment[1].bytes==17834627072ULL);
 assert(role_image_activation_ram_bytes()==0);
 /* Captured pending materialization and embedded native legacy images keep their RAM. */
 image.segment[2]=(struct segment){.kind=3,.sector=40,.physical=0x100000,.bytes=4097};
 image.segment[3]=(struct segment){.kind=6,.sector=80,.physical=0x200000,.bytes=8193};
 assert(role_image_activation_ram_bytes()==ALIGN(4097,512)+ALIGN(8193,512));
 unloaded[2]=false;assert(role_image_activation_ram_bytes()==ALIGN(8193,512));
 unloaded[2]=true;unmaterialized[3]=false;
 assert(role_image_activation_ram_bytes()==ALIGN(4097,512));
 unmaterialized[3]=true;
 /* Source-only Flash/program disks and unrelated boot segments are not model reservations. */
 for(unsigned i=4;i<8;i++)image.segment[i]=(struct segment){.kind=i,.bytes=1ULL<<30};
 image.segment[4].kind=7;image.segment[5].kind=8;image.segment[6].kind=1;image.segment[7].kind=2;
 assert(role_image_activation_ram_bytes()==ALIGN(4097,512)+ALIGN(8193,512));
 /* Only the actual validated external descriptor ABI is exempt, not a legacy kind6 by name. */
 image.segment[0].reserved=0;image.segment[0].sector=100;image.segment[0].physical=0x300000;
 assert(role_image_activation_ram_bytes()==1381466112ULL+ALIGN(4097,512)+ALIGN(8193,512));
 return 0;
}
'''
with tempfile.TemporaryDirectory(prefix='modelos-activation-ram-budget-') as directory:
    binary=Path(directory)/'check'
    subprocess.run(['cc','-std=gnu11','-Wall','-Wextra','-Werror','-I',str(root),'-x','c','-','-o',str(binary)],input=prefix+actual+main,text=True,check=True)
    subprocess.run([str(binary)],check=True)
print('PASS actual RAM budget: external disk lengths excluded; captured/embedded pending RAM and owned states retained')
