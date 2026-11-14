#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Presence does no disk read; actual activation reads an aligned owned header."""
from pathlib import Path
import subprocess
import tempfile

root = Path(__file__).resolve().parents[2]


def function(path, prefix):
    source = (root / path).read_text()
    start = source.index(prefix)
    opening = source.index('{', start)
    depth, end = 1, opening + 1
    while depth:
        depth += (source[end] == '{') - (source[end] == '}')
        end += 1
    return source[start:end] + '\n'


prefix = r'''
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <alloca.h>
typedef uint8_t u8;typedef uint32_t u32;typedef uint64_t u64;
#include "os/image/native.h"
struct mos_object_id {u64 value;};
struct source_object {bool allocated;u64 physical,bytes;};
struct source_image {
 u64 bytes;u32 program_family;void *reader;
 int (*acquire)(void *,struct mos_object_id *,u64 *);
 int (*put)(void *);
};
static struct source_image source_default_image;
struct source_instance {bool image_header_read;struct source_object image_header;
 void *image_reader;u64 image_disk_bytes;const struct source_image *input;};
static int source_backing(struct source_instance *m,struct source_object *o,u32 tier,u32 kind,u64 bytes){
 (void)m;assert(!tier&&kind==4&&bytes==4096);void *p=NULL;assert(!posix_memalign(&p,4096,bytes));
 o->physical=(uintptr_t)p;o->bytes=bytes;o->allocated=true;return 0;
}
static u8 native_expected_header[sizeof(struct mos_native_model_header)];
static u8 disk_page[4096];static u64 disk_bytes;static u32 reads,closes;static u32 version;
struct mos_strata_disk {int unused;};static struct mos_strata_disk disk;
static struct {struct mos_strata_disk *disk;u64 token,bytes;} native_stream;
static int role_native_image_stream_open(void **reader,u64 *bytes){
 native_stream.disk=&disk;native_stream.token=7;native_stream.bytes=disk_bytes;
 *reader=(void *)7;*bytes=disk_bytes;return 0;
}
static u32 mos_strata_disk_read_limit(struct mos_strata_disk *d){assert(d==&disk);return 1U<<20;}
static int mos_strata_disk_read(struct mos_strata_disk *d,u64 sector,void *target,u32 bytes){
 assert(d==&disk&&!sector&&bytes==4096&&!((u64)target&511));
 memcpy(target,disk_page,bytes);reads++;return 0;
}
static int role_native_image_stream_close(void *reader){
 assert(reader==(void *)7);native_stream.disk=NULL;closes++;return 0;
}
static void *role_va(u64 p){return (void *)(uintptr_t)p;}
'''
code = prefix
code += function('os/platform/image.c', 'int role_native_image_stream_read(')
code += function('serve/engine/native-owner.c', 'static int source_image_present(')
code += function('serve/engine/native-image-binding.c', 'static int source_image_header_poll(')
code += r'''
__attribute__((noinline)) static int shifted_stack(unsigned bytes){
 volatile u8 *space=alloca(bytes+16);space[0]=1;space[bytes]=2;
 u32 before=reads;int present=source_image_present();assert(reads==before);
 struct source_instance m={.input=&source_default_image};
 assert(!role_native_image_stream_open(&m.image_reader,&m.image_disk_bytes));
 int rc=source_image_header_poll(&m);
 if(version==2)assert(rc==-EOPNOTSUPP&&!m.image_header_read&&reads==before+1);
 else {
  assert(!rc&&m.image_header_read&&reads==before+1);
  assert(source_image_header_poll(&m)==1&&reads==before+1);
 }
 assert(!role_native_image_stream_close(m.image_reader));free(role_va(m.image_header.physical));
 assert(space[0]==1&&space[bytes]==2);return present;
}
int main(void){
 for(version=2;version<=3;version++){
  memset(disk_page,0,sizeof(disk_page));
  struct mos_native_model_header h={.version=version,.header_bytes=4096,.bytes=20480,
   .weights_offset=4096,.weights_bytes=4096,.rope_offset=8192,.rope_bytes=4096,
   .programs_offset=12288,.programs_bytes=4096,.tensors=1,.programs=1,
   .attention_backend=1,.attention_maximum=2};
  memcpy(h.magic,"MOSNAT01",8);memcpy(disk_page,&h,sizeof(h));
  memcpy(native_expected_header,&h,sizeof(h));disk_bytes=h.bytes;source_default_image.bytes=h.bytes;
  if(version==3){
   struct mos_native_descriptor_locator loc={.offset=16384,.bytes=256,.version=1};
   memcpy(loc.magic,"MOSDESC1",8);memcpy(disk_page+sizeof(h),&loc,sizeof(loc));
  }
  for(u32 shift=16;shift<=512;shift+=16)assert(shifted_stack(shift)==1);
 }
 assert(reads==64&&closes==128&&!native_stream.disk);return 0;
}
'''
with tempfile.TemporaryDirectory(prefix='modelos-native-presence-') as directory:
    binary = Path(directory) / 'check'
    library = Path(directory) / 'image.a'
    subprocess.run(['rustc', '--edition=2021', '--crate-type=staticlib',
                    str(root / 'os/image/tests/image_host.rs'), '-Cpanic=abort',
                    '-Copt-level=1', '-o', str(library)], check=True)
    subprocess.run(['cc', '-O0' , '-std=gnu11', '-Wall', '-Wextra', '-Werror', '-I', str(root),
                    '-x', 'c', '-', '-x', 'none', str(library), '-ldl', '-lpthread', '-lm', '-o', str(binary)], input=code, text=True, check=True)
    subprocess.run([str(binary)], check=True)
print('PASS actual presence has no I/O; actual Rust admission rejects v2 and reads aligned owned v3 headers at 64 stack offsets')
