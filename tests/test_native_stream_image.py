"""Execute the production stream loader with large immutable source offsets."""
from pathlib import Path
import subprocess
import tempfile
import unittest


class NativeStreamImage(unittest.TestCase):
    def test_actual_stream_acquire_works_for_both_families_without_boot_rebinding(self):
        source=Path('serve/engine/native-owner.c').read_text()
        begin=source.index('static int source_stream_image_acquire_poll(')
        end=source.index('#if MOS_NATIVE_PROGRAM_FAMILY == 1\nstatic int source_vllm_post',begin)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'stream.h').write_text(source[begin:end])
            (root/'check.c').write_text(r'''
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <errno.h>
typedef uint8_t u8;typedef uint32_t u32;typedef uint64_t u64;
#define ALIGN(n,a) (((n)+(a)-1)&~((a)-1))
#define pr_info(...) ((void)0)
#include "serve/engine/native-image.h"
static int role_native_image_stream_read(void *,u64,void *,u32);
static void role_pause(void){}
#include "serve/engine/native-image-read.h"
struct source_image {u64 bytes;u32 program_family,disk_slot;bool disk_slot_valid;};
struct object {u64 physical,bytes;bool allocated;};
struct source_instance {struct source_image *input;struct object image;
 bool image_held,image_streamed;void *image_reader;u64 weight_file_offset;
 struct mos_native_image_read image_read;};
static struct mos_native_model_header expected_header;
#define native_expected_header ((const u8 *)&expected_header)
static u8 backing[16384];static unsigned opens,reads,allocations,selected;
static int open_error,read_error;static bool corrupt;static u64 capacity,allocated_bytes;
static void *role_va(u64 physical){return (void *)(uintptr_t)physical;}
static int role_native_image_stream_open(void **reader,u64 *bytes){
 opens++;if(open_error)return open_error;*reader=(void *)1;*bytes=capacity;return 0;
}
static int role_native_image_stream_open_for(u32 slot,void **reader,u64 *bytes){
 selected=slot;return role_native_image_stream_open(reader,bytes);
}
static int source_backing(struct source_instance *m,struct object *o,u32 tier,u32 kind,u64 bytes){
 (void)m;assert(!tier&&kind==4&&bytes<=sizeof(backing));allocations++;allocated_bytes=bytes;
 *o=(struct object){.allocated=true,.physical=(u64)(uintptr_t)backing,.bytes=bytes};return 0;
}
static int role_native_image_stream_read(void *reader,u64 offset,void *out,u32 bytes){
 assert(reader==(void *)1);reads++;if(read_error)return read_error;
 if(!offset){assert(bytes==4096);memset(out,0,bytes);memcpy(out,&expected_header,sizeof(expected_header));if(corrupt)((u8 *)out)[0]^=1;}
 else {assert(offset==expected_header.programs_offset&&bytes==2048);memset(out,0x5a,bytes);}
 return 0;
}
#include "stream.h"
int main(void){
 expected_header=(struct mos_native_model_header){.bytes=5ULL<<30,.weights_offset=4096,
  .programs_offset=(5ULL<<30)-4096,.programs_bytes=2048};
 memcpy(expected_header.magic,"MOSNAT01",8);capacity=expected_header.bytes;
 for(u32 family=0;family<2;family++){
  struct source_image input={.bytes=capacity,.program_family=family};
  struct source_instance m={.input=&input};unsigned before=reads;
  assert(!source_stream_image_acquire(&m));
  assert(m.image_held&&m.image_streamed&&m.image_reader&&(m.weight_file_offset==4096));
  assert(allocated_bytes==8192&&m.image.bytes<capacity&&reads-before==2);
  assert(backing[4096]==0x5a);assert(!source_stream_image_acquire(&m)&&reads-before==2);
  m=(struct source_instance){.input=&input};before=reads;
  assert(!source_stream_image_acquire_poll(&m)&&reads-before==1&&!m.image_held&&m.image_reader);
  assert(source_stream_image_acquire_poll(&m)==1&&reads-before==2&&m.image_held);
  assert(source_stream_image_acquire_poll(&m)==1&&reads-before==2);
 }
 struct source_image input={.bytes=capacity,.disk_slot_valid=true,.disk_slot=7};
 struct source_instance m={.input=&input};assert(!source_stream_image_acquire(&m)&&selected==7);
 /* Unsupported legacy opens return before validating generated external
  * metadata; a caller may retain the old embedded fallback only here. */
 m=(struct source_instance){.input=&input};open_error=-EOPNOTSUPP;
 unsigned before=allocations;assert(source_stream_image_acquire(&m)==-EOPNOTSUPP);
 assert(!m.image_reader&&!m.image_streamed&&!m.image_held&&allocations==before);
 open_error=-EBUSY;assert(source_stream_image_acquire(&m)==-EBUSY&&!m.image_reader);
 open_error=0;corrupt=true;m=(struct source_instance){.input=&input};
 assert(source_stream_image_acquire(&m)==-EINVAL&&m.image_reader&&m.image.allocated&&!m.image_held);
 corrupt=false;read_error=-EIO;m=(struct source_instance){.input=&input};
 assert(source_stream_image_acquire(&m)==-EIO&&m.image_reader&&m.image.allocated&&!m.image_held);
 read_error=0;capacity--;m=(struct source_instance){.input=&input};
 assert(source_stream_image_acquire(&m)==-EINVAL&&m.image_reader&&!m.image.allocated);
 assert(opens>2);return 0;
}
''')
            subprocess.run(['cc','-std=c11','-Wall','-Wextra','-Werror','-I.',
                '-fsanitize=address,undefined',str(root/'check.c'),'-o',str(root/'check')],check=True)
            subprocess.run([str(root/'check')],check=True)


if __name__=='__main__':unittest.main()
