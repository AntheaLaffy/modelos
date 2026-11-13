"""Execute actual native activation functions against explicit device completions."""
from pathlib import Path
import subprocess
import tempfile
import unittest


class NativeActivation(unittest.TestCase):
    def test_actual_weight_poll_keeps_staging_and_ownership_until_exact_fence(self):
        source=Path('serve/engine/native-owner.c').read_text()
        begin=source.index('static int source_load_weight_poll(')
        end=source.index('static int source_load_buffers(',begin)
        poll_begin=source.index('static int source_load_poll(')
        poll_end=source.index('/* Boot/legacy clients',poll_begin)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'activation.h').write_text(source[begin:end]+source[poll_begin:poll_end])
            (root/'check.c').write_text(r'''
#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
typedef uint8_t u8;typedef uint32_t u32;typedef uint64_t u64;
#define min_t(t,a,b) ((t)(a)<(t)(b)?(t)(a):(t)(b))
#define wmb() ((void)0)
#define pr_info(...) ((void)0)
struct object {u64 va,bytes,physical,map;bool mapped;};
struct mos_ce_transfer {u64 lease,ticket;};
struct mos_native_model_op {u32 kind,copy_bytes;u64 source,destination;};
struct source_instance {
 struct mos_ce_transfer ce_load;
 struct object staging,weights,image;
 u32 load_phase,load_chunk,load_release;
 int load_error;bool live,image_streamed,load_copy_active,pending;
 u64 load_weight_at,load_weight_bytes,load_copy_deadline,weight_file_offset,load_phase_at;
 void *image_reader;u32 signal[1024];u64 lease;
};
static u64 now;static int ce_available=1,compute_busy,poll_status,return_error,post_error,read_error,unmap_error;
static unsigned posts,reads,drops,unmaps,retired,buffers,compute_posts;
static u64 last_from,last_to;static u32 last_bytes;
static void *role_va(u64 physical){return (void *)(uintptr_t)physical;}
static u64 role_now_ns(void){return now;}
static u32 *source_signal(struct source_instance *m){return m->signal;}
static u64 source_signal_va(struct source_instance *m){(void)m;return 0x100000;}
static int mos_ce_transfer_acquire(struct mos_ce_transfer *t){
 if(!ce_available)return -ENODEV;t->lease=22;return 0;
}
static int mos_ce_transfer_start(struct mos_ce_transfer *t,u64 from,u64 to,u64 bytes,u64 push,u32 *commands,u64 release,u32 *word,u32 value){
 assert(t->lease&&!t->ticket);assert(push==0x100200&&release==0x100280);
 (void)commands;(void)word;assert(value);posts++;last_from=from;last_to=to;last_bytes=bytes;
 t->ticket=posts;return post_error;
}
static int mos_ce_transfer_poll(struct mos_ce_transfer *t){
 assert(t->lease&&t->ticket);if(poll_status==1)t->ticket=0;return poll_status;
}
static int mos_ce_transfer_release(struct mos_ce_transfer *t){
 assert(!t->ticket);if(return_error)return return_error;t->lease=0;return 0;
}
static int source_take_channel(struct source_instance *m){if(compute_busy)return -EBUSY;m->lease=33;return 0;}
static int source_drop_channel(struct source_instance *m){assert(!m->pending&&!m->load_copy_active);m->lease=0;drops++;return 0;}
static int source_poll_stream(struct source_instance *m){assert(m->lease&&m->pending);if(poll_status==1)m->pending=false;return poll_status;}
static int source_reset_stream(struct source_instance *m){assert(m->lease&&!m->pending);return 0;}
static int source_emit(struct source_instance *m,const struct mos_native_model_op *op){
 assert(m->lease);last_from=op->source;last_to=op->destination;last_bytes=op->copy_bytes;return 0;
}
static int source_post(struct source_instance *m){m->pending=true;compute_posts++;return 0;}
static int role_native_image_stream_read(void *reader,u64 offset,void *destination,u32 bytes){
 (void)reader;(void)offset;assert(destination&&bytes<=1U<<20);reads++;return read_error;
}
static int source_retire_object(struct object *o){assert(o->mapped);o->mapped=false;retired++;return 0;}
static int mos_role_gpu_unmap(u64 map){assert(map);unmaps++;return unmap_error;}
static int source_wait_map(u64 map){assert(map);return 0;}
static int source_load_prepare(struct source_instance *m){m->load_phase=2;return 0;}
static int source_load_program(struct source_instance *m){m->load_phase++;return 0;}
static int source_load_weights(struct source_instance *m){m->load_phase=6;return 0;}
static int source_load_buffers(struct source_instance *m){assert(m->load_phase==8&&!m->live);buffers++;m->live=true;return 0;}
static int source_activation_error(const char *name,int line,int rc){(void)name;(void)line;return rc;}
#include "activation.h"
static u8 stage[1U<<20];
static struct source_instance model(bool stream,u64 bytes){
 return (struct source_instance){.load_phase=6,.load_weight_bytes=bytes,.weight_file_offset=4096,
 .image_streamed=stream,.weights={.va=0x1000000000ULL},
 .image={.va=0x2000000000ULL,.map=7,.mapped=true},
 .staging={.va=0x3000000000ULL,.physical=(u64)(uintptr_t)stage,.bytes=sizeof(stage),.mapped=true}};
}
int main(void){
 struct source_instance a=model(true,(2U<<20)+512),b=model(true,512);
 /* Posting and pending polls never reread/reuse the staging buffer. */
 assert(!source_load_poll(&a)&&a.load_copy_active&&reads==1&&posts==1&&!a.live);
 assert(last_from==a.staging.va&&last_to==a.weights.va&&last_bytes==1U<<20);
 assert(!source_load_poll(&a)&&reads==1&&a.load_weight_at==0);
 /* Independent Instance and immutable source state remain distinct. */
 b.load_weight_at=0;assert(!b.load_copy_active&&!b.live);
 poll_status=1;assert(!source_load_poll(&a)&&a.load_weight_at==1U<<20&&reads==1);
 assert(!source_load_poll(&a)&&reads==2&&last_to==a.weights.va+(1U<<20));
 assert(!source_load_poll(&a));assert(!source_load_poll(&a)&&last_bytes==512);
 assert(!source_load_poll(&a)&&a.load_weight_at==a.load_weight_bytes&&!a.live);
 return_error=-EIO;assert(source_load_poll(&a)==-EIO&&a.ce_load.lease&&!a.live&&a.load_phase==6);
 /* A failed lease return remains sticky/owned rather than publishing Ready. */
 assert(source_load_poll(&a)==-EIO&&a.ce_load.lease);a.load_error=0;return_error=0;
 assert(!source_load_poll(&a)&&!a.ce_load.lease&&a.load_phase==7&&!a.live);
 assert(!source_load_poll(&a)&&retired==1&&a.load_phase==8&&!a.live);
 assert(source_load_poll(&a)==1&&a.live&&buffers==1);
 /* RAM Image >4GiB uses all chunks; no intermediate fence is whole readiness. */
 a=model(false,(5ULL<<30)+512);unsigned before=posts;unmaps=0;
 while(a.load_phase==6){assert(!source_load_poll(&a));assert(!a.live&&!unmaps);}
 assert(posts-before==6&&a.load_weight_at==(5ULL<<30)+512);
 assert(!source_load_poll(&a)&&unmaps==1&&!a.image.mapped&&!a.live);
 assert(source_load_poll(&a)==1);
 /* A missing CE falls back before work publication and yields on busy compute. */
 ce_available=0;compute_busy=1;a=model(true,1024);before=reads;
 assert(!source_load_poll(&a)&&!a.lease&&!a.load_copy_active&&reads==before);
 compute_busy=0;assert(!source_load_poll(&a)&&a.lease&&a.pending&&compute_posts==1);
 poll_status=0;assert(!source_load_poll(&a)&&a.pending&&reads==before+1);
 poll_status=1;assert(!source_load_poll(&a)&&!a.lease&&!a.pending&&drops==1);
 /* An uncertain CE post/poll/timeout never frees source/destination/lease. */
 ce_available=1;post_error=-EIO;a=model(true,512);
 assert(source_load_poll(&a)==-EIO&&a.ce_load.lease&&a.ce_load.ticket&&a.staging.mapped&&!a.live);
 post_error=0;poll_status=-EIO;a=model(true,512);assert(!source_load_poll(&a));
 assert(source_load_poll(&a)==-EIO&&a.ce_load.ticket&&a.load_copy_active&&!a.live);
 poll_status=0;a=model(true,512);assert(!source_load_poll(&a));now=a.load_copy_deadline;
 assert(source_load_poll(&a)==-ETIMEDOUT&&a.ce_load.ticket&&a.staging.mapped&&!a.live);
 /* Even a fully copied RAM Image is retained on unmap rejection. */
 now=0;poll_status=1;unmap_error=-EIO;a=model(false,512);
 assert(!source_load_poll(&a));assert(!source_load_poll(&a));assert(!source_load_poll(&a));
 assert(source_load_poll(&a)==-EIO&&a.image.mapped&&!a.live);
 puts("PASS actual activation exact fences, bounded staging, >4GiB, contention and error retention");
 return 0;
}
''')
            subprocess.run(['cc','-std=c11','-Wall','-Wextra','-Werror',
                '-Wno-misleading-indentation','-fsanitize=address,undefined',
                str(root/'check.c'),'-o',str(root/'check')],check=True)
            subprocess.run([str(root/'check')],check=True)


if __name__=='__main__':unittest.main()
