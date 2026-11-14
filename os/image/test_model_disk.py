"""Exercise the actual external-model disk ports with a stale boot length."""
from pathlib import Path
import subprocess
import tempfile
import unittest


class NativeDiskCapacity(unittest.TestCase):
    def test_actual_capacity_bounds_reader_and_retained_tokens(self):
        root=Path(__file__).resolve().parents[2]
        source=(root/'os/platform/image.c').read_text()
        def function(name):
            start=source.index('int '+name+'(')
            end=source.index('\n}',start)+2
            return source[start:end]+'\n'
        code=r'''
#include <assert.h>
#include <stdint.h>
#include <string.h>
#include <errno.h>
typedef uint8_t u8;typedef uint32_t u32;typedef uint64_t u64;
#define pr_info(...) ((void)0)
#include "os/platform/model-disk.h"
struct segment {u32 kind,reserved;u64 physical,bytes,sector;u32 crc32,pad;};
static struct {u32 version,segments;struct segment segment[2];} image={
 .version=2,.segments=2,.segment={{.kind=6,.reserved=1,.bytes=512},{.kind=6,.reserved=2,.bytes=8192}}};
struct mos_strata_disk {u64 capacity;};
static struct mos_strata_disk devices[2]={{4096},{2048}},*native_disk,*prefetch_disk;
static struct {struct mos_strata_disk *disk;u32 slot;u64 bytes,token;} native_stream;
static u64 native_stream_next;static unsigned opens,closes,reads;static int failure;
static int mos_strata_disk_open(const char *name,struct mos_strata_disk **out){
 if(failure)return failure;assert(name);opens++;
 *out=!strcmp(name,"model-vda")?devices:!strcmp(name,"model-vdb")?devices+1:0;
 assert(*out);return 0;
}
static u64 mos_strata_disk_bytes(struct mos_strata_disk *disk){return disk->capacity;}
static void mos_strata_disk_close(struct mos_strata_disk *disk){assert(disk);closes++;}
static u32 mos_strata_disk_read_limit(struct mos_strata_disk *disk){(void)disk;return 1024;}
static int mos_strata_disk_read(struct mos_strata_disk *disk,u64 sector,void *target,u32 bytes){
 assert(bytes<=1024&&sector*512<=disk->capacity&&bytes<=disk->capacity-sector*512);
 reads++;memset(target,0xab,bytes);return 0;
}
'''
        code+=function('role_native_image_stream_open_for')
        code+=function('role_native_image_stream_read')
        code+=function('role_native_image_stream_close')
        code+=r'''
int main(void){
 void *reader=(void *)91;u64 bytes=92;u8 data[3072] __attribute__((aligned(512)));
 /* The device, not an old system Image, declares both larger and smaller sizes. */
 assert(!role_native_image_stream_open_for(0,&reader,&bytes)&&bytes==4096);
 void *old=reader;assert(native_stream.bytes==4096);
 assert(!role_native_image_stream_read(reader,1024,data,3072)&&reads==3);
 for(unsigned i=0;i<sizeof(data);i++)assert(data[i]==0xab);
 unsigned before=reads;
 assert(role_native_image_stream_read(reader,4096,data,512)==-EINVAL);
 assert(role_native_image_stream_read(reader,3584,data,1024)==-EINVAL);
 assert(role_native_image_stream_read(reader,1,data,512)==-EINVAL);
 assert(role_native_image_stream_read(reader,0,data+1,512)==-EINVAL&&reads==before);
 assert(!role_native_image_stream_close(reader)&&closes==1);
 assert(role_native_image_stream_read(old,0,data,512)==-ESTALE);
 assert(!role_native_image_stream_open_for(1,&reader,&bytes)&&bytes==2048&&reader!=old);
 assert(role_native_image_stream_read(old,0,data,512)==-ESTALE);
 assert(!role_native_image_stream_read(reader,1536,data,512));
 assert(!role_native_image_stream_close(reader)&&closes==2);
 reader=(void *)91;bytes=92;devices[0].capacity=0;
 assert(role_native_image_stream_open_for(0,&reader,&bytes)==-EINVAL&&reader==(void *)91&&bytes==92);
 devices[0].capacity=513;
 assert(role_native_image_stream_open_for(0,&reader,&bytes)==-EINVAL&&reader==(void *)91&&bytes==92);
 failure=-EIO;assert(role_native_image_stream_open_for(0,&reader,&bytes)==-EIO&&reader==(void *)91&&bytes==92);
 assert(opens==closes&&!native_stream.disk);
 return 0;
}
'''
        with tempfile.TemporaryDirectory() as directory:
            binary=Path(directory)/'native-disk'
            subprocess.run(['cc','-std=gnu11','-Wall','-Wextra','-Werror','-I',str(root),
                            '-x','c','-','-o',str(binary)],input=code,text=True,check=True)
            subprocess.run([str(binary)],check=True)
