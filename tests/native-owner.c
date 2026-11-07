/* SPDX-License-Identifier: MIT */
/* Host-only ownership/admission tests. GPU methods are deliberate mocks;
 * completion is supplied explicitly and never qualifies model arithmetic. */
#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <errno.h>
#include <assert.h>
#define ARRAY_SIZE(a) (sizeof(a)/sizeof((a)[0]))
#define ALIGN(v,a) (((v)+(a)-1)&~((a)-1))
#define min(a,b) ((a)<(b)?(a):(b))
#define min_t(t,a,b) min((t)(a),(t)(b))
#define max_t(t,a,b) ((t)(a)>(t)(b)?(t)(a):(t)(b))
#define static_assert _Static_assert
#define wmb() ((void)0)
#define pr_info(...) ((void)0)
#define pr_err(...) ((void)0)
static void *role_va(uint64_t p){return (void *)(uintptr_t)p;}
static uint64_t role_now_ns(void){static uint64_t t;return ++t;}
static void role_pause(void){}
uint64_t mos_gpu_clock(void){return 0;}
#include "serve/core/core.h"
struct mos_object_id;
int role_gpu_image_acquire(struct mos_object_id *,uint64_t *);
int role_gpu_image_put(void);
int role_gpu_image_release(void);
#include "serve/engine/native-owner.c"
static bool channel_held;
static u64 channel_generation;
int m3_native_channel_acquire(struct mos_native_aliases *aliases,u64 *lease) {
    assert(!channel_held && !source_model.pending && !source_model.step_queued);
    memset(aliases,0,sizeof(*aliases));*lease=++channel_generation;channel_held=true;return 0;
}
int m3_native_channel_release(u64 lease,u32 put) {
    assert(channel_held && lease==channel_generation && !source_model.pending && !source_model.step_queued);
    channel_held=false;return 0;
}
int mos_native_channel_init(struct mos_native_channel *channel,const struct mos_native_channel_aliases *aliases) {return 0;}
u32 mos_native_put(const struct mos_native_channel *channel) {return 0;}
static int forward_error,posts,completion;
static bool moving_ready,moving_committed,corrupt_copy;
static struct source_object *moving;
static u8 *move_from,*move_to;
static u32 target_tier;
static u64 next_move=1000;
static struct mos_native_dma copies[8];
static unsigned copy_count;
int mos_role_gpu_move_post(u64 ticket,u32 tier,u64 alias,u64 *out) {
    assert(alias==source_model.move_va && !source_model.pending);
    moving=source_model.kv.map==ticket?&source_model.kv:&source_model.weights;
    assert(moving->map==ticket && tier!=moving->tier);
    move_from=role_va(moving->physical);move_to=malloc(moving->bytes);assert(move_to);
    target_tier=tier;moving_committed=false;moving_ready=false;*out=++next_move;return 0;
}
int mos_role_gpu_mapping_granule(u64 ticket) {return 4096;}
int mos_role_gpu_poll(u64 ticket) {
    assert(ticket==next_move);
    if(!moving_ready)return 0;
    return 1;
}
int mos_role_gpu_move_copy(u64 ticket,u64 *from,u64 *to,u64 *bytes) {
    assert(ticket==next_move && moving_ready && !moving_committed);
    *from=moving->va;*to=source_model.move_va;*bytes=moving->bytes;return 0;
}
int mos_role_gpu_move_commit(u64 ticket) {
    assert(ticket==next_move && !source_model.pending && completion);
    moving_committed=true;moving_ready=false;return 0;
}
int mos_role_object_location(struct mos_object_id id,u64 *address,u64 *bytes,u32 *tier) {
    assert(id.slot==moving->id.slot && moving_ready && moving_committed);
    *address=(uintptr_t)move_to;*bytes=moving->bytes;*tier=target_tier;
    return 0;
}
static u8 *copy_address(u64 va,u32 bytes) {
    struct source_object *guard=&source_model.move_guard;
    if(va>=guard->va && va-guard->va<=guard->bytes && bytes<=guard->bytes-(va-guard->va))return (u8 *)role_va(guard->physical)+va-guard->va;
    if(va>=source_model.move_va && va-source_model.move_va<=moving->bytes && bytes<=moving->bytes-(va-source_model.move_va))return move_to+va-source_model.move_va;
    assert(va>=moving->va && va-moving->va<=moving->bytes && bytes<=moving->bytes-(va-moving->va));
    return (moving_committed?move_to:move_from)+va-moving->va;
}
int mos_native_model_forward(const struct mos_native_forward *f,const uint32_t *last,size_t n,
                            void *context,int (*emit)(void *,const struct mos_native_model_op *)) {
    assert(f->rows>0 && n==f->outputs && last[n-1]==f->rows-1);
    if(forward_error)return forward_error;
    struct mos_native_model_op op={.kind=1,.source=0x4200000000,.destination=0x4300000000,.copy_bytes=8};
    return emit(context,&op);
}
int mos_native_dma_pushbuffer(const struct mos_native_dma *d,uint32_t *p){memset(p,0,17*4);p[15]=0x200180c0;p[16]=(1U<<26)|(1U<<2)|(1U<<3);assert(copy_count<8);copies[copy_count++]=*d;return 0;}
int mos_native_acquire_pushbuffer(uint64_t p,uint32_t value,uint32_t *out){memset(out,0,6*4);return 0;}
int mos_native_rebind(const struct mos_native_prepared *p,uint64_t a,uint8_t *b,size_t c,const uint8_t *v,size_t n,const struct mos_native_windows *w,struct mos_native_prepared *out){return -EINVAL;}
int mos_native_qmd_with_local(const struct mos_native_launch *l,const struct mos_native_local *m,uint32_t *q,uint8_t *b,size_t n){return -EINVAL;}
int mos_native_local_pushbuffer(const struct mos_native_local *l,uint32_t *p){return -EINVAL;}
int mos_native_qmd(const struct mos_native_launch *l,uint32_t *q,uint8_t *b,size_t n){return -EINVAL;}
int mos_native_pushbuffer_with_windows(uint64_t a,const struct mos_native_windows *w,uint32_t *p){return -EINVAL;}
int mos_native_post(struct mos_native_channel *c,uint64_t p,uint32_t n,uint32_t *release,uint32_t value,uint64_t *ticket){assert(n==17*copy_count+6*(copy_count-1));posts++;*ticket=1;return 0;}
int mos_native_poll(struct mos_native_channel *c,uint64_t ticket){
    assert(ticket==1);
    if(completion) {
        for(unsigned i=0;i<copy_count;i++)if(copies[i].bytes!=8)
            memcpy(copy_address(copies[i].destination,copies[i].bytes),copy_address(copies[i].source,copies[i].bytes),copies[i].bytes);
        if(corrupt_copy && moving_committed)((u8 *)role_va(source_model.move_guard.physical))[8192]^=1;
        copy_count=0;
    }
    return completion;
}
static void move_until_forward(void) {
    unsigned cycles=0;
    while(source_model.move_stage) {
        unsigned stage=source_model.move_stage;u32 out;
        if(stage==1 || stage==3) {
            moving_ready=false;assert(source_poll(&out)==0 && source_model.move_stage==stage);
            moving_ready=true;
        } else {
            completion=0;assert(source_poll(&out)==0 && source_model.move_stage==stage);
            completion=1;
        }
        assert(source_poll(&out)==0);
        if(stage==3) {free(move_from);move_from=NULL;}
        assert(++cycles<16);
    }
    assert(source_model.step_queued && source_model.pending);
}
int main(void) {
    struct mos_native_forward *f=&source_model.forward;
    source_model.live=true;source_model.used[0]=true;
    source_model.metadata.physical=(uintptr_t)calloc(1,65536);source_model.metadata.va=0x4500000000;
    source_model.metadata.bytes=65536;source_model.metadata.mapped=true;
    source_model.frames.physical=(uintptr_t)calloc(1,(uint64_t)SOURCE_FRAMES*SOURCE_FRAME_BYTES+SOURCE_COMMAND_BYTES+4096);
    source_model.frames.va=0x4600000000;
    assert(source_model.metadata.physical && source_model.frames.physical);
    uint64_t cursor=source_model.metadata.va;
    f->ids=cursor;cursor+=4096;f->positions=cursor;cursor+=4096;f->slots=cursor;cursor+=4096;
    f->lengths=cursor;cursor+=4096;f->indptr=cursor;cursor+=4096;f->indices=cursor;cursor+=4096;f->tokens=cursor;cursor+=4096;f->counter_zero=cursor;cursor+=4096;f->qo=cursor;cursor+=4096;
    struct mos_native_model_op metadata={.kind=2,.destination=cursor,.copy_bytes=4,.parameters={0x12,0x34,0x56,0x78}};
    assert(source_emit(NULL,&metadata)==0 && !memcmp(source_meta_cpu(cursor),metadata.parameters,4));
    metadata.destination=source_model.metadata.va+source_model.metadata.bytes-2;
    assert(source_emit(NULL,&metadata)==-EINVAL);
    metadata.destination=cursor;metadata.copy_bytes=sizeof(metadata.parameters)+1;
    assert(source_emit(NULL,&metadata)==-EINVAL);
    metadata.copy_bytes=4;source_model.pending=true;
    assert(source_emit(NULL,&metadata)==-EINVAL);source_model.pending=false;
    struct mos_work w={.handle={.slot=0},.request=1,.count=3};uint32_t prompt[]={10,20,30},out[1];
    assert(source_reserve(&w,prompt)==0);assert(source_reserve(&w,prompt)==-EINVAL);
    assert(source_model.reserved_slots==130);
    struct mos_submission batch[64];
    for(unsigned i=0;i<64;i++)batch[i]=(struct mos_submission){.count=512,.budget=1};
    assert(source_admit_check(64,batch)==-EMSGSIZE); /* Never fits, not retryable overload. */
    for(unsigned i=0;i<64;i++)batch[i]=(struct mos_submission){.count=128,.budget=128};
    assert(source_admit_check(64,batch)==-ENOSPC); /* Fits an empty pool, existing request owns credits. */
    assert(source_prefill_quantum(64,1,&w)==64);
    forward_error=-ENOSPC;
    assert(source_submit(0,1,&w)==-ENOSPC && posts==0 && !source_model.pending);
    assert(source_model.positions[0]==0);
    forward_error=0;
    assert(source_submit(0,1,&w)==0 && posts==1 && source_model.pending);
    assert(source_drop_channel()==-EBUSY && channel_held);
    uint32_t *indptr=source_meta_cpu(f->indptr);uint64_t *indices=source_meta_cpu(f->indices);
    uint64_t *qo=source_meta_cpu(f->qo);
    assert(f->phase==0 && f->max_extend==3 && qo[0]==0 && qo[1]==3);
    assert(indptr[0]==0 && indptr[1]==0); /* No retained prefix yet. */
    struct mos_work other={.handle={.slot=1},.request=9,.count=3};
    assert(source_reserve(&other,prompt)==0);
    assert(source_release(&other)==0); /* Unrelated GPU work owns no slot here. */
    *(uint32_t *)source_meta_cpu(f->counter_zero)=41;
    assert(source_release(&w)==-EBUSY);assert(source_submit(0,1,&w)==-EBUSY);
    assert(*(uint32_t *)source_meta_cpu(f->counter_zero)==41);
    assert(source_poll(out)==0 && source_model.positions[0]==0);
    completion=1;*(uint64_t *)source_meta_cpu(f->tokens)=123;
    assert(source_poll(out)==1 && out[0]==123 && source_model.positions[0]==3);
    assert(source_submit(0,1,&w)==-EINVAL && posts==1);
    w.position=3;w.token=123;completion=0;source_model.profiling=true;
    assert(source_submit(1,1,&w)==0 && posts==2 && source_model.pending);
    assert(f->phase==1 && f->rows==1 && f->outputs==1);
    assert(indptr[0]==0 && indptr[1]==4);
    for(unsigned i=0;i<4;i++)assert(indices[i]==source_model.slot[0][i]);
    assert(source_model.profile_step && source_submit(1,1,&w)==-EBUSY && source_model.profile_step);
    completion=1;assert(source_poll(out)==1 && source_model.positions[0]==4);
    /* A host mock cannot qualify device clocks; never report its zero clock
     * as valid GPU execution time. The accepted decode still retires once. */
    assert(source_model.times[2]==1 && source_model.times[13]==0 && source_model.times[15]==1);
    assert(source_model.times[3]>0 && source_model.times[4]>=source_model.times[5]);
    source_model.profiling=false;
    assert(source_release(&w)==0);
    assert(source_model.reserved_slots==0 && source_admit_check(64,batch)==0);
    struct mos_work short_request={.handle={.slot=2},.request=10,.count=3};
    assert(source_reserve_budget(&short_request,prompt,1)==0 && source_model.reserved_slots==3);
    assert(source_release(&short_request)==0 && source_model.reserved_slots==0);
    /* Chunked prefill references only previous chunks, while qo indexes new
     * rows. A later decode uses all committed prefix and the current token. */
    w.position=0;w.request=2;assert(source_reserve(&w,prompt)==0);
    assert(source_prefill_quantum(2,1,&w)==2);completion=0;
    assert(source_submit(0,1,&w)==0 && posts==3);
    assert(qo[1]==2 && indptr[1]==0 && f->max_extend==2);
    completion=1;assert(source_poll(out)==1 && source_model.positions[0]==2);
    w.position=2;completion=0;assert(source_submit(0,1,&w)==0 && posts==4);
    assert(qo[1]==1 && f->max_extend==1 && indptr[1]==2);
    for(unsigned i=0;i<2;i++)assert(indices[i]==source_model.slot[0][i]);
    completion=1;assert(source_poll(out)==1 && source_model.positions[0]==3);
    assert(source_release(&w)==0);
    for(unsigned i=1;i<SOURCE_KV_SLOTS;i++)assert(!source_model.used[i]);
    w.position=0;w.request=3;assert(source_reserve(&w,prompt)==0);
    memset(source_model.used,1,sizeof(source_model.used));
    assert(source_submit(0,1,&w)==-ENOSPC && posts==4 && !source_model.pending);
    assert(source_model.positions[0]==0);
    /* The actual provider defers the accepted Step through two MMU fences and
     * a copy semaphore per object, then launches the same model forward. */
    assert(source_release(&w)==0);memset(source_model.used,0,sizeof(source_model.used));source_model.used[0]=true;
    source_model.move_va=0x4700000000;
    source_model.move_guard=(struct source_object){.allocated=true,.mapped=true,.tier=0,.bytes=5*4096,.va=0x4800000000,.physical=(uintptr_t)malloc(5*4096)};
    struct source_object *objects[]={&source_model.kv,&source_model.weights};
    for(unsigned j=0;j<2;j++) {
        *objects[j]=(struct source_object){.allocated=true,.mapped=true,.tier=1,.bytes=8192,.va=0x4900000000+(u64)j*8192,.map=10+j,.id={.slot=100+j},.physical=(uintptr_t)malloc(8192)};
        for(unsigned i=0;i<8192;i++)((u8 *)role_va(objects[j]->physical))[i]=(u8)(i*13+j*71);
    }
    w.request=4;completion=0;assert(source_reserve(&w,prompt)==0);
    assert(source_prefill_quantum(64,1,&w)==64);
    assert(source_submit(0,1,&w)==0 && source_model.step_queued && source_model.move_stage==1 && !source_model.pending);
    assert(source_release(&w)==-EBUSY);assert(source_submit(0,1,&w)==-EBUSY);
    move_until_forward();
    completion=1;assert(source_poll(out)==1);assert(source_release(&w)==0);
    for(unsigned j=0;j<2;j++) {
        assert(objects[j]->tier==0);
        for(unsigned i=0;i<8192;i++)assert(((u8 *)role_va(objects[j]->physical))[i]==(u8)(i*13+j*71));
    }
    /* A wider prefill changes residency in the opposite direction. */
    uint32_t large[512];for(unsigned i=0;i<512;i++)large[i]=i;
    w=(struct mos_work){.handle={.slot=0},.request=5,.count=512};
    completion=0;assert(source_reserve(&w,large)==0);assert(source_prefill_quantum(512,1,&w)==512);
    assert(source_submit(0,1,&w)==0);move_until_forward();
    completion=1;assert(source_poll(out)==1);assert(source_release(&w)==0);
    for(unsigned j=0;j<2;j++) {
        assert(objects[j]->tier==1);
        for(unsigned i=0;i<8192;i++)assert(((u8 *)role_va(objects[j]->physical))[i]==(u8)(i*13+j*71));
    }
    /* A real copy-byte mismatch must fail the accepted Step, not launch its
     * forward or release its Request under a successful-looking completion. */
    w=(struct mos_work){.handle={.slot=0},.request=6,.count=3};
    completion=0;assert(source_reserve(&w,prompt)==0);assert(source_prefill_quantum(64,1,&w)==64);
    assert(source_submit(0,1,&w)==0);moving_ready=true;assert(source_poll(out)==0);
    completion=1;assert(source_poll(out)==0);moving_ready=true;assert(source_poll(out)==0);
    free(move_from);move_from=NULL;corrupt_copy=true;
    assert(source_poll(out)==-EIO && source_model.step_queued && source_model.move_stage==4);
    assert(source_release(&w)==-EBUSY);
    for(unsigned j=0;j<2;j++)free(role_va(objects[j]->physical));
    free(role_va(source_model.move_guard.physical));
    free(role_va(source_model.frames.physical));free(role_va(source_model.metadata.physical));
    puts("NATIVE_OWNER_HOST_PASS causal indices, failed staging, KV admission, pending ownership and exact ticket retirement; no GPU arithmetic");
}
