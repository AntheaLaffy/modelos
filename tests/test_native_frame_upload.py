"""Actual owner frame upload: bounded live ranges and final-ticket ordering."""
from pathlib import Path
import subprocess
import tempfile
import unittest


class NativeFrameUpload(unittest.TestCase):
    def test_live_prefixes_keep_final_acquire_and_failed_encoding_unpublished(self):
        source=Path('serve/engine/native-owner.c').read_text()
        begin=source.index('static int source_upload_frames(')
        end=source.index('static int source_post(',begin)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'upload.h').write_text(source[begin:end])
            (root/'check.c').write_text(r'''
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <errno.h>
typedef uint8_t u8;typedef uint16_t u16;typedef uint32_t u32;typedef uint64_t u64;
#include "serve/gpu-native/native.h"
#define MOS_NATIVE_PROGRAM_FAMILY 1
#define SOURCE_CONSTANT_BYTES 2048U
#define SOURCE_QMD_BYTES 512U
#define MOS_PROFILE_DMA_BYTES 0
#define MOS_PROFILE_ACQUIRES 1
struct object {u64 va,bytes;bool mapped;};
struct source_image {u32 program_family;};
static const struct source_image vllm_input={1};
struct source_instance {
 const struct source_image *input;
 unsigned frames_used,words,ops,release,command_bytes;
 bool pending,frame_constants_ready,frame_upload_pending,profile_step;
 struct {bool valid;} compiled;
 struct object frames,frame_input;
 u64 times[2];u32 push[256];
};
static struct mos_native_dma copies[2];
static unsigned calls,fail_copy,waits;
static int fail_wait;
static unsigned source_stream_frames(struct source_instance *m){(void)m;return 8192;}
static unsigned source_stream_commands(struct source_instance *m){return m->command_bytes;}
static u64 source_qmd_offset(struct source_instance *m,unsigned i){(void)m;return 8192ULL*2048+(u64)i*512;}
static u64 source_signal_va(struct source_instance *m){(void)m;return 0x300000000ULL;}
static u32 *source_commands(struct source_instance *m){return m->push;}
int mos_native_dma_pushbuffer(const struct mos_native_dma *d,u32 *out){
 assert(calls<2);copies[calls++]=*d;
 if(calls==fail_copy)return -EIO;
 for(unsigned i=0;i<17;i++)out[i]=0xa0000000U+calls*32+i;
 return 0;
}
int mos_native_acquire_pushbuffer(u64 address,u32 value,u32 out[6]){
 assert(address==0x300000000ULL&&value==~0U);waits++;
 if(fail_wait)return -EIO;
 for(unsigned i=0;i<6;i++)out[i]=0xb0000000U+i;
 return 0;
}
#include "upload.h"
static void init(struct source_instance *m,unsigned n,bool cached){
 memset(m,0,sizeof(*m));m->frames_used=n;m->words=17;m->ops=1;m->release=1;
 m->input=&vllm_input;
 m->command_bytes=sizeof(m->push);m->profile_step=true;
 m->compiled.valid=m->frame_constants_ready=cached;
 m->frames=(struct object){0x100000000ULL,8192ULL*2560,true};
 m->frame_input=(struct object){0x200000000ULL,8192ULL*2560,true};
 for(unsigned i=0;i<m->words;i++)m->push[i]=0xdead0000U+i;
 calls=waits=fail_copy=0;fail_wait=0;
}
int main(void){
 struct source_instance m,before;
 unsigned shapes[]={1,365,401,473,5840,8192};
 for(unsigned s=0;s<sizeof(shapes)/sizeof(shapes[0]);s++)for(unsigned cached=0;cached<2;cached++){
  unsigned n=shapes[s];init(&m,n,cached);before=m;
  assert(!source_upload_frames(&m));assert(calls==(cached?1:2)&&waits==1);
  unsigned last=calls-1;u64 qmd=8192ULL*2048;
  if(!cached){
   assert(copies[0].source==m.frame_input.va&&copies[0].destination==m.frames.va);
   assert(copies[0].bytes==n*2048&&copies[0].value==~0U-1);
   assert(copies[0].bytes<=qmd&&copies[0].value!=copies[last].value);
  }
  assert(copies[last].source==m.frame_input.va+qmd&&copies[last].destination==m.frames.va+qmd);
  assert(copies[last].bytes==n*512&&copies[last].value==~0U);
  assert(m.words==17+(cached?23:40)&&m.ops==2&&m.release==1&&m.frame_upload_pending);
  assert(!memcmp(m.push+(cached?23:40),before.push,17*4));
  assert(m.times[0]==(u64)n*(cached?512:2560)&&m.times[1]==1);
 }
 for(unsigned fail=1;fail<=3;fail++){
  init(&m,401,false);before=m;
  if(fail<=2)fail_copy=fail;else fail_wait=1;
  assert(source_upload_frames(&m)==-EIO&&!memcmp(&m,&before,sizeof(m)));
 }
 init(&m,401,false);m.command_bytes=(17+39)*4;before=m;
 assert(source_upload_frames(&m)==-EINVAL&&!calls&&!memcmp(&m,&before,sizeof(m)));
 init(&m,401,false);m.pending=true;before=m;
 assert(source_upload_frames(&m)==-EINVAL&&!calls&&!memcmp(&m,&before,sizeof(m)));
 init(&m,401,false);m.frame_input.bytes=source_qmd_offset(&m,401)-1;before=m;
 assert(source_upload_frames(&m)==-EINVAL&&!calls&&!memcmp(&m,&before,sizeof(m)));
 init(&m,8193,false);before=m;
 assert(source_upload_frames(&m)==-EINVAL&&!calls&&!memcmp(&m,&before,sizeof(m)));
 return 0;
}
''')
            subprocess.run(['cc','-std=c11','-O1','-Wall','-Wextra','-Werror',
                '-fsanitize=address,undefined','-I.',str(root/'check.c'),'-o',str(root/'check')],check=True)
            subprocess.run([str(root/'check')],check=True)


if __name__=='__main__':unittest.main()
