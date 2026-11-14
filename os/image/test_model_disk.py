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

    def test_actual_restore_posts_only_the_admitted_external_flash_extent(self):
        root=Path(__file__).resolve().parents[2]
        source=(root/'os/platform/image.c').read_text()
        a=source.index('int role_image_source_restore_post(');b=source.index('\n}',a)+2
        code=r'''
#include <assert.h>
#include <stdint.h>
#include <stdbool.h>
#include <errno.h>
#include <stddef.h>
#include <string.h>
typedef uint32_t u32;typedef uint64_t u64;
#define ALIGN(x,a) (((x)+(a)-1)&~((a)-1))
#include "os/platform/model-disk.h"
struct segment {u32 kind,reserved;u64 physical,bytes,sector;u32 crc32,source_device;};
static struct {u32 segments;struct segment segment[1];} image={1,{{7,3,0,4096,8,19,0}}};
struct mos_strata_disk {u64 capacity;};
static struct mos_strata_disk medium={16384},*native_disk;
static int native_active_slot,native_result;static bool native_planned[1];
static u32 native_origin;
#define MOS_OFFLOAD_SOURCE_MODEL 3
#define MOS_OFFLOAD_SOURCE_BOOT 0
#define MOS_OFFLOAD_SOURCE(n) ((u64)(n)<<48)
struct mos_disk_extent {u64 logical,physical,bytes;};
static struct {u64 physical,bytes,begin,read_end,crc_end;u32 crc;} native_activation;
static unsigned reserved,posted,closed;static u64 source_offset;
static bool native_source_slot(u32 n){return n<image.segments;}
static int mos_offload_image_location(u32 n,u64 *p,u64 *bytes){(void)n;(void)p;(void)bytes;return -16;}
static int role_gpu_image_wait(void){return 0;}
static int image_disk_open(struct mos_strata_disk **out){*out=&medium;return 0;}
static int mos_strata_disk_open(const char *name,struct mos_strata_disk **out){assert(!strcmp(name,"model-vdc"));*out=&medium;return 0;}
static u64 mos_strata_disk_bytes(struct mos_strata_disk *d){return d->capacity;}
static void mos_strata_disk_close(struct mos_strata_disk *d){assert(d==&medium);closed++;}
static int mos_offload_image_bind_view(struct mos_strata_disk *d,u32 origin,const struct mos_disk_extent *e,u32 count){assert(d==&medium&&origin==5&&count==1&&!e->logical&&!e->physical&&e->bytes==medium.capacity);return 0;}
static int mos_offload_image_unbind_view(u32 origin){assert(origin==5);return 0;}
static int mos_offload_image_reserve(u32 n,u64 from,u64 into,u64 bytes){assert(!n&&!into&&bytes==4096);source_offset=from;reserved++;return 0;}
static int mos_offload_image_target(u32 n,u64 *p,u64 *bytes){assert(!n);*p=0x100000;*bytes=4096;return 0;}
static u64 role_now_ns(void){return 1;}
static int native_image_crc(void *unused){(void)unused;return 0;}
static int mos_offload_image_post_cpu(u32 n,int (*fn)(void *),void *arg){assert(!n&&fn==native_image_crc&&arg==&native_activation);posted++;return 0;}
'''+source[a:b]+r'''
int main(void){
 assert(!role_image_source_restore_post(0)&&reserved==1&&posted==1&&source_offset==MOS_OFFLOAD_SOURCE(5)+4096);
 assert(native_activation.bytes==4096&&native_activation.crc==19);
 /* Explicit host completion/reset between independent adapter scenarios. */
 native_disk=NULL;native_planned[0]=false;reserved=posted=0;
 image.segment[0].kind=8;medium.capacity=8191;
 assert(role_image_source_restore_post(0)==-EINVAL&&!reserved&&!posted&&closed==1&&!native_disk);
 medium.capacity=8192;
 assert(!role_image_source_restore_post(0)&&reserved==1&&posted==1);
 native_disk=NULL;native_planned[0]=false;reserved=posted=0;
 image.segment[0].kind=6;image.segment[0].sector=0;medium.capacity=8192;
 assert(role_image_source_restore_post(0)==-EINVAL&&!reserved&&!posted&&closed==2);
 return 0;
}
'''
        with tempfile.TemporaryDirectory() as directory:
            binary=Path(directory)/'flash-part'
            subprocess.run(['cc','-std=gnu11','-Wall','-Wextra','-Werror','-I',str(root),
                            '-x','c','-','-o',str(binary)],input=code,text=True,check=True)
            subprocess.run([str(binary)],check=True)
