#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Run actual reset preparation against a solid ZERO bank with two layer planes.

A 64KiB span is divisible by8192, but clearing one token needs data in both
32KiB planes. A byte-prefix inference would leave the second plane dirty.
"""
from pathlib import Path
import subprocess
import tempfile
root=Path(__file__).resolve().parents[2]
source=(root/'serve/offload/model.c').read_text()
start=source.index('static int joint_reset_prepare(struct joint_owner *o) {')
end=source.index('\n}',start)+2
prefix=r'''
#include <assert.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
typedef uint8_t u8;typedef uint32_t u32;typedef uint64_t u64;
#include "serve/gpu-native/native.h"
#define JOINT_WARM_COPIES 0
#define MOS_DATA_ZERO 0
#define MOS_DATA_RAW 1
#define min_t(t,a,b) ((t)(a)<(t)(b)?(t)(a):(t)(b))
#define pr_info(...) ((void)0)
struct mos_data_span {u64 offset,bytes,source;u32 kind,reserved;};
struct mos_data_bank {u32 alias,no_reset,first,count;};
struct mos_data_source {u32 count;struct mos_data_bank *banks;struct mos_data_span *spans;struct {u64 va;} *aliases;};
struct data {const struct mos_data_source *source;struct {u32 tier;} *banks;};
struct joint_owner {struct data *load_data;struct {void *cpu;u64 va;} frame;
 u64 reset_copies_offset,release_offset,copy_release_offset,reset_command_offset;
 u32 reset_length,reset_copies;size_t reset_words;};
static struct {struct {u64 va,bytes;} zero,zero_dev;} joint_device;
static unsigned char bank[65552];
int mos_native_dma_batch_pushbuffer(const struct mos_native_dma *copies,size_t count,u32 *out,size_t cap,size_t *words) {
 (void)out;assert(cap>=count*17);assert(count==65);*words=count*11+6;
 for(size_t i=0;i<count;i++) {
  assert(copies[i].source==joint_device.zero_dev.va);
  assert(copies[i].destination>=0x100000);
  u64 offset=copies[i].destination-0x100000;
  assert(offset+copies[i].bytes<=sizeof(bank));memset(bank+offset,0,copies[i].bytes);
 }
 return 0;
}
'''
main=r'''
int main(void) {
 struct mos_data_span spans[]={{0,65536,0,MOS_DATA_ZERO,8192},{65536,16,0,MOS_DATA_RAW,0},{65536,16,0,MOS_DATA_ZERO,0}};
 struct mos_data_bank banks[]={{0,0,0,3},{0,1,0,1},{0,0,0,1}};
 struct mos_data_source source={.count=3,.banks=banks,.spans=spans};
 source.aliases=calloc(1,sizeof(*source.aliases));source.aliases[0].va=0x100000;
 struct data data={.source=&source};data.banks=calloc(3,sizeof(*data.banks));data.banks[0].tier=data.banks[1].tier=1;
 struct joint_owner o={.load_data=&data,.reset_copies=128};
 o.frame.cpu=calloc(1,32768);o.reset_command_offset=16384;
 joint_device.zero_dev.va=0x900000;joint_device.zero_dev.bytes=1024;
 u32 lengths[]={0,1,158,8192};
 for(u32 n=0;n<4;n++) {
  o.reset_length=lengths[n];memset(bank,0x7f,sizeof(bank));
  assert(!joint_reset_prepare(&o));
  /* Cell0 of layer1 is32KiB into this one solid, integral ZERO span. */
  assert(bank[32768]==0);
  for(size_t i=0;i<sizeof(bank);i++)assert(bank[i]==0);
 }
 free(o.frame.cpu);free(data.banks);free(source.aliases);return 0;
}
'''
with tempfile.TemporaryDirectory(prefix='modelos-reset-layout-') as directory:
    binary=str(Path(directory)/'check')
    subprocess.run(['cc','-std=gnu11','-Wall','-Wextra','-Werror','-Wno-type-limits','-I',str(root),'-x','c','-','-o',binary],input=prefix+source[start:end]+main,text=True,check=True)
    subprocess.run([binary],check=True)
print('PASS actual reset: all layer planes cleared, independently of prompt length/reserved field')
