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
#include "serve/core/core.h"
struct mos_object_id;
int role_gpu_image_acquire(struct mos_object_id *,uint64_t *);
int role_gpu_image_put(void);
#include "serve/engine/native-owner.c"
static int forward_error,posts,completion;
int mos_native_model_forward(const struct mos_native_forward *f,const uint32_t *last,size_t n,
                            void *context,int (*emit)(void *,const struct mos_native_model_op *)) {
    assert(f->rows>0 && n==f->outputs && last[n-1]==f->rows-1);
    if(forward_error)return forward_error;
    struct mos_native_model_op op={.kind=1,.source=0x4200000000,.destination=0x4300000000,.copy_bytes=8};
    return emit(context,&op);
}
int mos_native_dma_pushbuffer(const struct mos_native_dma *d,uint32_t *p){memset(p,0,17*4);assert(d->bytes==8);return 0;}
int mos_native_acquire_pushbuffer(uint64_t p,uint32_t value,uint32_t *out){return -EINVAL;}
int mos_native_rebind(const struct mos_native_prepared *p,uint64_t a,uint8_t *b,size_t c,const uint8_t *v,size_t n,const struct mos_native_windows *w,struct mos_native_prepared *out){return -EINVAL;}
int mos_native_qmd_with_local(const struct mos_native_launch *l,const struct mos_native_local *m,uint32_t *q,uint8_t *b,size_t n){return -EINVAL;}
int mos_native_local_pushbuffer(const struct mos_native_local *l,uint32_t *p){return -EINVAL;}
int mos_native_qmd(const struct mos_native_launch *l,uint32_t *q,uint8_t *b,size_t n){return -EINVAL;}
int mos_native_pushbuffer_with_windows(uint64_t a,const struct mos_native_windows *w,uint32_t *p){return -EINVAL;}
int mos_native_post(struct mos_native_channel *c,uint64_t p,uint32_t n,uint32_t *release,uint32_t value,uint64_t *ticket){assert(n==17);posts++;*ticket=1;return 0;}
int mos_native_poll(struct mos_native_channel *c,uint64_t ticket){assert(ticket==1);return completion;}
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
    f->lengths=cursor;cursor+=4096;f->indptr=cursor;cursor+=4096;f->indices=cursor;cursor+=4096;f->tokens=cursor;cursor+=4096;f->counter_zero=cursor;cursor+=4096;f->qo=cursor;cursor+=4096;f->flashinfer.indices=cursor;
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
    assert(source_prefill_quantum(64,1,&w)==64);
    forward_error=-ENOSPC;
    assert(source_submit(0,1,&w)==-ENOSPC && posts==0 && !source_model.pending);
    assert(source_model.positions[0]==0);
    forward_error=0;
    assert(source_submit(0,1,&w)==0 && posts==1 && source_model.pending);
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
    w.position=3;w.token=123;completion=0;
    assert(source_submit(1,1,&w)==0 && posts==2 && source_model.pending);
    assert(f->phase==1 && f->rows==1 && f->outputs==1);
    assert(indptr[0]==0 && indptr[1]==4);
    for(unsigned i=0;i<4;i++)assert(indices[i]==source_model.slot[0][i]);
    completion=1;assert(source_poll(out)==1 && source_model.positions[0]==4);
    assert(source_release(&w)==0);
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
    free(role_va(source_model.frames.physical));free(role_va(source_model.metadata.physical));
    puts("NATIVE_OWNER_HOST_PASS causal indices, failed staging, KV admission, pending ownership and exact ticket retirement; no GPU arithmetic");
}
