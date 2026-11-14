"""Production materialization primitive: one bounded disk operation per owner pass."""
from pathlib import Path
import subprocess
import tempfile
import unittest


class NativeImageRead(unittest.TestCase):
    def test_actual_reader_bounds_each_pass_and_never_publishes_partial_programs(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'check.c').write_text(r'''
#include <assert.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
typedef uint8_t u8;typedef uint32_t u32;typedef uint64_t u64;
#include "serve/engine/native-image.h"
static unsigned calls;static int error,corrupt;
static struct mos_native_model_header header;
static int role_native_image_stream_read(void *reader,u64 offset,void *out,u32 bytes){
 assert(reader==(void *)7);calls++;assert(bytes<=1U<<20);
 if(error)return error;
 if(!offset){assert(bytes==4096);memset(out,0,bytes);memcpy(out,&header,sizeof(header));if(corrupt)((u8 *)out)[0]^=1;}
 else {assert(offset>=header.programs_offset);memset(out,(offset-header.programs_offset)/(1U<<20)+1,bytes);}
 return 0;
}
#include "os/image/payload.h"
int main(void){
 header=(struct mos_native_model_header){.programs_offset=5ULL<<30,.programs_bytes=(2U<<20)+512,.bytes=(5ULL<<30)+(3U<<20)};
 memcpy(header.magic,"MOSNAT01",8);
 u64 capacity=4096+header.programs_bytes;
 u8 *ram=malloc(capacity+1);assert(ram);ram[capacity]=0x5a;
 struct mos_image_payload_read read={0};
 assert(!mos_image_payload_poll(&read,(void *)7,&header,ram,capacity,role_native_image_stream_read)&&calls==1&&read.cursor==4096);
 assert(!mos_image_payload_poll(&read,(void *)7,&header,ram,capacity,role_native_image_stream_read)&&calls==2);
 assert(!mos_image_payload_poll(&read,(void *)7,&header,ram,capacity,role_native_image_stream_read)&&calls==3);
 assert(mos_image_payload_poll(&read,(void *)7,&header,ram,capacity,role_native_image_stream_read)==1&&calls==4&&read.cursor==capacity);
 assert(ram[4096]==1&&ram[4096+(1U<<20)]==2&&ram[capacity-1]==3&&ram[capacity]==0x5a);
 assert(mos_image_payload_poll(&read,(void *)7,&header,ram,capacity,role_native_image_stream_read)==1&&calls==4);
 read.cursor=0;corrupt=1;
 assert(mos_image_payload_poll(&read,(void *)7,&header,ram,capacity,role_native_image_stream_read)==-22&&!read.cursor);
 corrupt=0;error=-116;unsigned before=calls;
 assert(mos_image_payload_poll(&read,(void *)7,&header,ram,capacity,role_native_image_stream_read)==-116&&!read.cursor&&calls==before+1);
 error=0;assert(!mos_image_payload_poll(&read,(void *)7,&header,ram,capacity,role_native_image_stream_read));
 u64 cursor=read.cursor;error=-5;
 assert(mos_image_payload_poll(&read,(void *)7,&header,ram,capacity,role_native_image_stream_read)==-5&&read.cursor==cursor);
 error=0;before=calls;
 assert(mos_image_payload_poll(&read,(void *)7,&header,ram,capacity-1,role_native_image_stream_read)==-22&&calls==before);
 read.cursor=4097;assert(mos_image_payload_poll(&read,(void *)7,&header,ram,capacity,role_native_image_stream_read)==-22&&calls==before);
 assert(mos_image_payload_poll(NULL,(void *)7,&header,ram,capacity,role_native_image_stream_read)==-22);
 read.cursor=0;header.programs_offset=UINT64_MAX-1023;
 header.programs_bytes=512;header.bytes=UINT64_MAX;
 assert(!mos_image_payload_poll(&read,(void *)7,&header,ram,4608,role_native_image_stream_read));
 assert(mos_image_payload_poll(&read,(void *)7,&header,ram,4608,role_native_image_stream_read)==1);
 assert(read.cursor==4608&&ram[4096]==1);
 free(ram);return 0;
}
''')
            decoder = root / 'image.a'
            subprocess.run(['rustc', '--edition=2021', '--crate-type=staticlib',
                'os/image/tests/image_host.rs', '-Cpanic=abort', '-Copt-level=1',
                '-o', str(decoder)], check=True)
            subprocess.run(['cc','-std=c11','-Wall','-Wextra','-Werror','-I.',
                '-fsanitize=address,undefined',str(root/'check.c'),str(decoder),'-ldl','-lpthread','-lm','-o',str(root/'check')],check=True)
            subprocess.run([str(root/'check')],check=True)


if __name__=='__main__':unittest.main()
