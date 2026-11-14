/* SPDX-License-Identifier: MIT */
/* Actual platform source-port code, with explicit host-only Move completions. */
#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>
#include <assert.h>
#include <errno.h>
#include "os/platform/model-disk.h"
typedef uint8_t u8;
typedef uint32_t u32;
typedef uint64_t u64;
#define __packed __attribute__((packed))
#define __aligned(n) __attribute__((aligned(n)))
#define ARRAY_SIZE(a) (sizeof(a)/sizeof((a)[0]))
#define ALIGN(v,a) (((v)+(a)-1)&~((a)-1))
static void pr_info(const char *format,...){(void)format;}
#include "serve/offload/moves.h"
struct mos_object_id {u64 namespace;u32 slot,generation;};
struct mos_strata_disk {int open;};
static struct mos_strata_disk disk;
static struct {bool allocated,resident,held;u64 address,bytes,source;} slots[8];
static bool bound,complete,crc_broken,unbind_broken;
static int post_error,posted_slot=-1;
static unsigned polls,opens,closes,reserves,put_counts[8];
static unsigned stream_disk_slot;
static int (*continuation)(void *,mos_u32);
static void *continuation_context;
static void *role_va(u64 p){return (void *)(uintptr_t)p;}
static void role_pause(void){}
static u64 role_now_ns(void){return 0;}
int role_gpu_image_wait(void){return 0;}
u64 mos_role_memory_free_bytes(void);
static u32 crc32(const void *,u64);
int mos_strata_disk_open(const char *,struct mos_strata_disk **);
void mos_strata_disk_close(struct mos_strata_disk *);
u64 mos_strata_disk_bytes(struct mos_strata_disk *);
u32 mos_strata_disk_read_limit(struct mos_strata_disk *);
int mos_strata_disk_read(struct mos_strata_disk *,u64,void *,size_t);
/* Both declarations/state and functions below come from production image.c. */
#include "image-source-under-test.h"
static u32 crc32(const void *p,u64 bytes) {
    for(unsigned i=0;i<8;i++)if((uintptr_t)p==slots[i].address && bytes==image.segment[i].bytes)
        return image.segment[i].crc32+(crc_broken?1:0);
    assert(0);return 0;
}
u64 mos_role_memory_free_bytes(void) {
    u64 free=1ULL<<30;
    for(unsigned i=0;i<8;i++)if(slots[i].allocated)free-=slots[i].bytes;
    return free;
}
int mos_strata_disk_open(const char *name,struct mos_strata_disk **out) {
    assert((!strcmp(name,"vda")||!strcmp(name,"model-vda")||!strcmp(name,"model-vdb")) && !disk.open);
    stream_disk_slot=!strcmp(name,"model-vdb")?1:5;
    disk.open=1;*out=&disk;opens++;return 0;
}
u64 mos_strata_disk_bytes(struct mos_strata_disk *p){assert(p==&disk&&p->open);return image.segment[stream_disk_slot].bytes;}
u32 mos_strata_disk_read_limit(struct mos_strata_disk *p){assert(p==&disk&&p->open);return 512;}
int mos_strata_disk_read(struct mos_strata_disk *p,u64 sector,void *destination,size_t bytes){
    assert(p==&disk&&p->open&&bytes<=512&&sector*512+bytes<=image.segment[stream_disk_slot].bytes);
    memset(destination,0x2a,bytes);return 0;
}
void mos_strata_disk_close(struct mos_strata_disk *p) {
    assert(p==&disk && disk.open && !bound);disk.open=0;closes++;
}
int mos_offload_image_bind(struct mos_strata_disk *p) {
    assert(p==&disk && disk.open && !bound);bound=true;return 0;
}
int mos_offload_image_unbind(void) {
    assert(bound && posted_slot<0);
    if(unbind_broken)return -EIO;
    bound=false;return 0;
}
int mos_offload_image_bind_view(struct mos_strata_disk *p,mos_u32 source,const struct mos_disk_extent *extent,mos_u32 count) {
    assert(source==native_origin && count==1 && !extent->logical && !extent->physical);
    assert(extent->bytes==mos_strata_disk_bytes(p));return mos_offload_image_bind(p);
}
int mos_offload_image_unbind_view(mos_u32 source) {
    assert(source==native_origin);return mos_offload_image_unbind();
}
int mos_offload_image_location(mos_u32 slot,mos_u64 *address,mos_u64 *bytes) {
    if(!slots[slot].resident)return -ENOENT;
    *address=slots[slot].address;*bytes=slots[slot].bytes;return 0;
}
int mos_offload_image_target(mos_u32 slot,mos_u64 *address,mos_u64 *bytes) {
    assert(bound && slots[slot].allocated);
    *address=slots[slot].address;*bytes=slots[slot].bytes;return 0;
}
int mos_offload_image_reserve(mos_u32 slot,mos_u64 source,mos_u64 destination,mos_u64 bytes) {
    assert(bound && !slots[slot].allocated && !destination);
    assert(source==MOS_OFFLOAD_SOURCE(native_origin)+image.segment[slot].sector*512 && bytes==ALIGN(image.segment[slot].bytes,512));
    slots[slot].source=source;slots[slot].bytes=bytes;slots[slot].allocated=true;reserves++;return 0;
}
int mos_offload_image_post_cpu(mos_u32 slot,int (*run)(void *,mos_u32),void *ctx) {
    assert(bound && posted_slot<0 && slots[slot].allocated && !slots[slot].resident);
    if(post_error)return post_error;
    continuation=run;continuation_context=ctx;posted_slot=slot;return 0;
}
int mos_offload_image_poll(void) {
    assert(posted_slot>=0);polls++;
    if(!complete)return 0;
    int rc=continuation(continuation_context,0);
    if(!rc)slots[posted_slot].resident=true;
    posted_slot=-1;return rc?rc:1;
}
int mos_offload_image_acquire(mos_u32 slot,struct mos_object_id *out) {
    if(!slots[slot].resident || slots[slot].held)return -EBUSY;
    slots[slot].held=true;*out=(struct mos_object_id){7,slot,1};return 0;
}
int mos_offload_image_put(mos_u32 slot) {
    if(!slots[slot].held)return -EINVAL;
    slots[slot].held=false;put_counts[slot]++;return 0;
}
int mos_offload_image_release(mos_u32 slot) {
    if(slots[slot].held || posted_slot>=0)return -EBUSY;
    assert(slots[slot].allocated);slots[slot].allocated=false;slots[slot].resident=false;return 0;
}
int main(void) {
    image.segments=6;prefetch_slot=0;native_slot=1;
    for(unsigned i=1;i<=5;i+=4) {
        image.segment[i]=(struct segment){.kind=6,.bytes=4096*(i+1),.sector=8*(i+1),.crc32=i*11};
        slots[i].address=0x100000+i*0x10000;slots[i].bytes=image.segment[i].bytes;
        slots[i].allocated=true;native_planned[i]=true;
    }
    struct mos_object_id id={0};u64 bytes=0;
    assert(role_image_source_acquire(0,&id,&bytes)==-EINVAL && !id.namespace && !bytes);
    assert(role_image_source_restore_post(6)==-EINVAL && !opens);
    assert(role_image_source_restore_post(5)==0);
    assert(native_active_slot==5 && !reserves && disk.open && bound);
    assert(role_image_source_restore_post(1)==-EBUSY);
    assert(role_image_source_restore_poll(1)==-ESTALE && !polls);
    assert(role_image_source_restore_poll(5)==0 && polls==1);
    complete=true;assert(role_image_source_restore_poll(5)==1 && polls==2);
    assert(!disk.open && !native_planned[5] && native_planned[1]);
    assert(role_image_source_acquire(5,&id,&bytes)==0 && id.slot==5 && bytes==24576);
    assert(role_image_source_acquire(5,&id,&bytes)==-EBUSY && opens==1);
    assert(role_image_source_put(1)==-EINVAL && !put_counts[5]);
    assert(role_image_source_release(5)==-EBUSY && slots[5].held);
    assert(role_image_source_put(5)==0 && put_counts[5]==1);
    assert(role_image_source_release(5)==0 && !slots[5].allocated && slots[1].allocated);
    /* Only this Image owns the terminal result if unbind must be retried. */
    assert(role_gpu_image_restore_post()==0);unbind_broken=true;
    assert(role_gpu_image_restore_poll()==-EIO && native_result==1 && disk.open && bound);
    unsigned terminal_polls=polls;
    assert(role_image_source_restore_poll(5)==-ESTALE && polls==terminal_polls);
    assert(role_image_source_restore_post(5)==-EBUSY);
    unbind_broken=false;assert(role_gpu_image_restore_poll()==1 && polls==terminal_polls);
    assert(role_gpu_image_acquire(&id,&bytes)==0 && id.slot==1 && !slots[5].held);
    assert(role_gpu_image_put()==0 && role_gpu_image_release()==0);
    /* A rejected post retains only its own reserved destination for retry. */
    post_error=-ENOSPC;assert(role_image_source_restore_post(5)==-ENOSPC);
    assert(reserves==1 && native_planned[5] && !native_disk && !bound);
    post_error=0;assert(role_image_source_restore_post(5)==0 && reserves==1);
    /* A native restore takes no checksum since the CRC check was removed
     * (quotes 157, 158); the fenced Move publishes the bytes. */
    crc_broken=true;assert(role_image_source_restore_poll(5)==1 && slots[5].resident);
    assert(!native_disk && !slots[1].allocated && slots[5].allocated);
    assert(role_image_source_release(5)==0 && !slots[5].allocated);
    assert(opens==closes);
    image.version=2;image.segment[5].reserved=1;image.segment[5].physical=0;
    image.segment[5].sector=image.segment[5].crc32=0;native_slot=5;
    void *reader=NULL;bytes=0;u8 data[1024] __attribute__((aligned(512)));
    assert(!role_native_image_stream_open(&reader,&bytes)&&reader&&bytes==image.segment[5].bytes);
    void *foreign=NULL;assert(role_native_image_stream_open(&foreign,&bytes)==-EBUSY&&!foreign);
    assert(role_native_image_stream_read((void*)~0UL,0,data,512)==-ESTALE);
    assert(role_native_image_stream_read(reader,1,data,512)==-EINVAL);
    assert(!role_native_image_stream_read(reader,0,data,sizeof(data)));
    for(unsigned i=0;i<sizeof(data);i++)assert(data[i]==0x2a);
    assert(role_native_image_stream_close((void*)~0UL)==-ESTALE);
    assert(!role_native_image_stream_close(reader)&&!native_stream.disk);
    assert(role_native_image_stream_read(reader,0,data,512)==-ESTALE);
    /* Explicit enumeration and stable source selection. Altering the default
     * while another reader is open cannot change its extent or device. */
    image.segment[1].reserved=2;image.segment[1].physical=0;
    image.segment[1].sector=image.segment[1].crc32=0;
    image.version=4;image.segment[5].kind=8;image.segment[5].source_device=3;
    assert(!strcmp(role_image_source_name(5),"model-vdc"));
    image.segment[5].kind=6;image.segment[5].source_device=0;
    u64 descriptor[3]={99,99,99};
    assert(role_native_image_source_next(0,descriptor)==2&&descriptor[0]==1&&descriptor[1]==2&&descriptor[2]==8192);
    assert(role_native_image_source_next(2,descriptor)==6&&descriptor[0]==5);
    assert(!role_native_image_source_next(6,descriptor)&&role_native_image_source_next(0,NULL)==-EINVAL);
    void *second=NULL;assert(!role_native_image_stream_open_for(1,&second,&bytes)&&second!=reader&&bytes==8192);
    native_slot=5;assert(!role_native_image_stream_read(second,7680,data,512));
    assert(role_native_image_stream_read(second,8192,data,512)==-EINVAL);
    assert(role_native_image_stream_read(reader,0,data,512)==-ESTALE);
    assert(role_native_image_stream_close(reader)==-ESTALE&&native_stream.disk);
    assert(role_native_image_stream_open_for(5,&foreign,&bytes)==-EBUSY);
    assert(!role_native_image_stream_close(second));
    assert(role_native_image_stream_open_for(0,&foreign,&bytes)==-EINVAL);
    native_stream_next=~0ULL;assert(role_native_image_stream_open_for(1,&foreign,&bytes)==-EOVERFLOW);
    puts("IMAGE_SOURCE_HOST_PASS selected Image slots, foreign completion rejection, borrower isolation, terminal unbind retry and bounded external stream; no GPU arithmetic");
}
