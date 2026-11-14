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
#define fallthrough __attribute__((__fallthrough__))
#define wmb() ((void)0)
#define pr_info(...) ((void)0)
#define pr_err(...) ((void)0)
static void *role_va(uint64_t p){return (void *)(uintptr_t)p;}
static uint64_t role_now_ns(void){static uint64_t t;return ++t;}
static void role_pause(void){}
uint64_t mos_gpu_clock(void){return 0;}
void m3_gpu_map_error(uint64_t va,uint64_t physical,uint64_t bytes,uint32_t tier,int status){}
#include "serve/core/core.h"
struct mos_object_id;
int role_gpu_image_acquire(struct mos_object_id *,uint64_t *);
int role_gpu_image_put(void);
int role_gpu_image_release(void);
/* Exercise the actual Instance C ABI in the absent-device protocol fixture.
 * Native owner methods below retain their explicit mock GPU completions. */
#define role_has_gpu false
static u32 role_fixture_inputs=3,role_fixture_outputs=2;
static const u32 role_fixture_input[]={10,20,30},role_fixture_output[]={101,102};
#include "serve/core/engine.c"
static const struct mos_native_tensor_source fixture_tensors[1];
static const struct mos_native_program_source fixture_programs[1];
static const struct source_image native_fixture_image={
 .bytes=4096,.tensors=fixture_tensors,.programs=fixture_programs,.tensor_count=1,.program_count=1,
 .attention_maximum=2,.layer_count=28,.hidden_size=1024,.intermediate_size=3072,
 .query_heads=16,.kv_heads=8,.head_dim=128,.vocab_size=151936,.epsilon_bits=0x358637bd,
 .kv_slots=147457,.sequence=8192,.output=8191,.batch=128,.rows=8192,.key=1,.name="CPU-native-fixture"
};
static struct source_layout native_fixture_layout;
#define SOURCE_ROWS (native_fixture_layout.rows)
#define SOURCE_SEQUENCE (native_fixture_layout.sequence)
#define SOURCE_KV_SLOTS (native_fixture_layout.kv_slots)
#define SOURCE_STORAGE_SLOTS (native_fixture_layout.kv_slots)
#define SOURCE_KV_REGION (native_fixture_layout.kv_region)
#define SOURCE_KV_CHUNK_TOKENS (native_fixture_layout.chunk_tokens)
#define SOURCE_FRAMES (native_fixture_layout.frames)
#define SOURCE_COMMAND_BYTES (native_fixture_layout.frames*30U*sizeof(u32))
#define SOURCE_QMD_OFFSET (native_fixture_layout.frames*SOURCE_CONSTANT_BYTES)
#define SOURCE_INDEX_CAPACITY (native_fixture_layout.index_capacity)
#define SOURCE_METADATA_BYTES (native_fixture_layout.metadata_bytes)
#define SOURCE_ATTN_BYTES (native_fixture_layout.attn_bytes)
#define SOURCE_ATTN_SPLITS (native_fixture_layout.attn_splits)
#define SOURCE_ATTN_UNEVEN (native_fixture_layout.attn_uneven)
#define SOURCE_INPUT_IDS (native_fixture_layout.input_ids)
#define SOURCE_INPUT_POSITIONS (native_fixture_layout.input_positions)
#define SOURCE_INPUT_SLOTS (native_fixture_layout.input_slots)
#define SOURCE_INPUT_LENGTHS (native_fixture_layout.input_lengths)
#define SOURCE_INPUT_QO (native_fixture_layout.input_qo)
#define SOURCE_SCRATCH_BYTES (native_fixture_layout.scratch_bytes)
static void fixture_pool_init(struct source_instance *model) {
    if(!model->input)model->input=&native_fixture_image;
    assert(!source_layout_derive(model->input,&model->layout));
    source_kv_pool_init(model);
}
int mos_role_training_bind(u64 *storage,size_t bytes,const struct mos_object_id *ids,size_t count) {abort();}
int mos_role_training_release(u64 *storage) {abort();}
/* Unsupported-family rejection exercises source_load's new common driver.
 * These hardware/materialization calls must never run in this CPU fixture. */
int mos_native_module_bytes(const u8 *p,size_t n,size_t *out){abort();}
int mos_native_function_offset(const u8 *p,size_t n,const u8 *name,size_t len,size_t *out){abort();}
int mos_native_load(const u8 *p,size_t n,u64 va,u8 *out,size_t cap,const struct mos_native_symbol *syms,size_t count){abort();}
int mos_native_entry_template(const u8 *p,size_t n,const u8 *name,size_t len,u64 va,u64 constants,u8 *out,size_t cap,const struct mos_native_windows *windows,struct mos_native_prepared *entry){abort();}
int mos_role_gpu_va_acquire(u64 bytes,u64 alignment,u64 *ticket,u64 *va){abort();}
int m3_gpu_placement(struct m3_owner_placement *out){abort();}
int m3_gpu_compute_units(u32 *out){abort();}
/* This full-owner fixture submits only its native family0 mocks. The other
 * family is linked into the same owner, but executing it here is a failure;
 * the separate vllm_owner fixture calls the real Rust composer instead. */
size_t mos_native_vllm8b_arena_bytes_v1(void){abort();}
size_t mos_native_vllm8b_arena_align_v1(void){abort();}
int mos_native_vllm8b_compose_step_v2(const struct mos_vllm8b_step_v1 *p,u64 *out,void *ctx,int (*emit)(void *,const struct mos_vllm8b_call_v2 *)){abort();}
int mos_native_vllm8b_prepare_metadata_v1(const struct mos_vllm8b_metadata_v1 *p,struct mos_vllm8b_metadata_views_v1 *out){abort();}
int mos_native_vllm8b_bind_metadata_v1(struct mos_vllm8b_step_v1 *p,const struct mos_vllm8b_metadata_views_v1 *v,u64 g){abort();}
int mos_native_vllm8b_resolve_call_v2(const struct mos_vllm8b_call_v2 *p,const struct mos_vllm8b_loaded_v2 *b,size_t n,u64 g,struct mos_vllm8b_binding_v2 *out){abort();}
static unsigned captured_reserves,captured_binds,captured_releases;
static u32 captured_prompt_limit=1024,captured_slot_limit=1152;
u32 mos_gpu_request_capacity(void){return 64;}
int mos_gpu_request_supported(u32 prompt,u32 slots){return prompt<=captured_prompt_limit && slots<=captured_slot_limit;}
int mos_gpu_reserve(const struct mos_work *w,const u32 *prompt){captured_reserves++;return 0;}
int mos_gpu_bind_slots(const struct mos_work *w,const u32 *slots,u32 count){captured_binds++;return 0;}
int mos_gpu_release(const struct mos_work *w){captured_releases++;return 0;}
static bool retained_training_receipt;
int mos_native_training_receipt(const u8 *data,size_t bytes,const struct mos_training_program *programs,u32 count,const struct mos_training_view *views,u32 view_count) {if(!data && !bytes)return retained_training_receipt?1:0;abort();}
int mos_native_training_gate_up_gradient(const struct mos_native_gate_up_gradient *gate,void *context,int (*emit)(void *,const struct mos_native_model_op *)) {abort();}
int mos_native_training_silu_gradient(const struct mos_native_silu_gradient *silu,void *context,int (*emit)(void *,const struct mos_native_model_op *)) {abort();}
int mos_native_training_down_gradient(const struct mos_native_down_gradient *down,void *context,int (*emit)(void *,const struct mos_native_model_op *)) {abort();}
int mos_native_training_norm_gradient(const struct mos_native_norm_gradient *norm,void *context,int (*emit)(void *,const struct mos_native_model_op *)) {abort();}
int mos_native_training_head_gradient(const struct mos_native_head_gradient *head,void *context,int (*emit)(void *,const struct mos_native_model_op *)) {abort();}
int mos_native_training_loss_gradient(const struct mos_native_loss_gradient *loss,void *context,int (*emit)(void *,const struct mos_native_model_op *)) {abort();}
int mos_native_model_lora_tape_forward_image(const struct mos_native_forward *f,const struct mos_native_lora *l,const struct mos_native_lora_tape *t,const u32 *rows,size_t count,void *context,int (*emit)(void *,const struct mos_native_model_op *)) {abort();}
int mos_native_model_lora_forward_image(const struct mos_native_forward *f,const struct mos_native_lora *l,const u32 *rows,size_t count,void *context,int (*emit)(void *,const struct mos_native_model_op *)) {abort();}
static void bind_object_group(struct source_object *o) {
    o->group_image=(struct mos_group_image){.rows=1,.members=1,.stride=o->bytes,.variants=~0U};
    assert(!mos_group_bind(&o->group,&o->group_image,&o->resident,sizeof(o->resident),0));
    source_residency_publish(o);
}
static struct source_instance source_model;
static struct source_instance *channel_model;
static bool channel_held;
static unsigned channel_release_busy;
static u64 channel_generation;
static u64 context_epoch;
u64 m3_native_channel_epoch(void){return context_epoch;}
static int resume_calls,resume_error;
int mos_gpu_resume(void){resume_calls++;return resume_error;}
int m3_native_channel_acquire(struct mos_native_aliases *aliases,u64 *lease) {
    if(channel_held)return -EBUSY;
    channel_model=(void *)((u8 *)lease-offsetof(struct source_instance,lease));
    assert(!channel_model->pending && !channel_model->step_queued);
    memset(aliases,0,sizeof(*aliases));*lease=++channel_generation;channel_held=true;return 0;
}
int m3_native_channel_acquire_on(u32 channel,struct mos_native_aliases *aliases,u64 *lease) {
    return channel?-EINVAL:m3_native_channel_acquire(aliases,lease);
}
u32 m3_native_channel_count(void){return 1;}
/* This ownership fixture exercises the compute-copy fallback. */
u32 m3_native_copy_channel(void){return ~0U;}
int role_native_image_stream_open_for(u32 slot,void **reader,u64 *bytes){abort();}
int role_native_image_stream_open(void **reader,u64 *bytes){(void)reader;(void)bytes;return -EOPNOTSUPP;}
int role_native_image_stream_read(void *reader,u64 offset,void *destination,u32 bytes){(void)reader;(void)offset;(void)destination;(void)bytes;return -EOPNOTSUPP;}
int role_native_image_stream_close(void *reader){(void)reader;return -EOPNOTSUPP;}
int m3_native_channel_release(u64 lease,u32 put) {
    assert(channel_held && lease==channel_generation && !channel_model->pending);
    if(channel_release_busy){channel_release_busy--;return -EBUSY;}
    channel_held=false;if(context_epoch!=~0ULL)context_epoch++;return 0;
}
int mos_native_channel_init(struct mos_native_channel *channel,const struct mos_native_channel_aliases *aliases) {return 0;}
u32 mos_native_put(const struct mos_native_channel *channel) {return 0;}
static int forward_error,posts,completion;
static bool moving_ready,moving_committed;
static int moving_error;static u64 moving_capacity=~0ULL;
#define PARKING_NAMESPACE 0x7061726bULL
static struct {void *data;u64 bytes;u32 generation;} parking_objects[4];
static bool parking_mock,parking_ready;
static int parking_unmap_error;
static u64 parking_ticket(unsigned index){return 0x100000+index;}
int mos_role_vram_alloc(u32 kind,u64 bytes,u64 alignment,struct mos_object_id *id) {
    if(!parking_mock)return -EIO;
    for(unsigned i=0;i<ARRAY_SIZE(parking_objects);i++)if(!parking_objects[i].data) {
        parking_objects[i].data=aligned_alloc(alignment,bytes);assert(parking_objects[i].data);
        memset(parking_objects[i].data,0xcc,bytes);
        parking_objects[i].bytes=bytes;
        *id=(struct mos_object_id){PARKING_NAMESPACE,i,++parking_objects[i].generation};return 0;
    }
    return -ENOSPC;
}
static struct source_object *moving;
static u8 *move_from,*move_to;
static u32 target_tier;
static u64 next_move=1000;
static struct mos_native_dma copies[SOURCE_FRAME_CAPACITY];
static unsigned copy_count;
int mos_role_gpu_move_post(u64 ticket,u32 tier,u64 alias,u64 *out) {
    assert(!channel_model->pending);
    moving=NULL;
    for(unsigned i=0;source_moving_object(channel_model,i);i++) {
        struct source_object *o=source_moving_object(channel_model,i);
        if(o->allocated && o->map==ticket){assert(!moving);moving=o;}
    }
    assert(moving && tier!=moving->tier);
    if(moving->bytes>moving_capacity)return -ENOSPC;
    assert(alias==channel_model->move_va+source_copy_alias_span(channel_model)); /* Mock mappings use4KiB leaves at every size. */
    move_from=role_va(moving->physical);move_to=malloc(moving->bytes);assert(move_to);
    target_tier=tier;moving_committed=false;moving_ready=false;*out=++next_move;return 0;
}
int mos_role_gpu_mapping_granule(u64 ticket) {return 4096;}
int mos_role_gpu_backing_geometry(struct mos_gpu_backing_geometry *out) {
 *out=(struct mos_gpu_backing_geometry){2ULL<<20,512ULL<<20};return 0;
}

/* The address-bound test deliberately stops before a real MMU operation. */
int mos_role_gpu_map(struct mos_object_id id,u64 va,u64 *ticket) {
    if(id.namespace!=PARKING_NAMESPACE)return -EIO;
    assert(parking_mock && parking_objects[id.slot].data);
    *ticket=parking_ticket(id.slot);return 0;
}

int mos_role_gpu_poll(u64 ticket) {
    if(parking_mock && ticket>=parking_ticket(0) && ticket<parking_ticket(ARRAY_SIZE(parking_objects)))return parking_ready;
    assert(ticket==next_move);
    if(moving_error)return moving_error;
    if(!moving_ready)return 0;
    return 1;
}
int mos_role_gpu_move_copy(u64 ticket,u64 *from,u64 *to,u64 *bytes) {
    assert(ticket==next_move && moving_ready && !moving_committed);
    *from=moving->va;*to=channel_model->move_alias;*bytes=moving->bytes;return 0;
}
int mos_role_gpu_move_commit(u64 ticket) {
    assert(ticket==next_move && !channel_model->pending && completion);
    moving_committed=true;moving_ready=false;return 0;
}
#define CONTEXT_NAMESPACE 0xc0710ULL
static struct {void *data;u64 bytes;u32 generation;} context_objects[MOS_REQUEST_CAPACITY+16];
/* This fixture owns RAM Program contexts only; it has no real GPU PTEs. */
u64 mos_role_object_stats(u64 bytes[15]) {
    memset(bytes,0,15*sizeof(*bytes));u64 count=0;
    for(unsigned i=0;i<ARRAY_SIZE(context_objects);i++)if(context_objects[i].data) {
        bytes[4]+=context_objects[i].bytes;count++;
    }
    return count;
}
int mos_role_ram_alloc(u32 kind,u64 bytes,u64 alignment,struct mos_object_id *id) {
    assert(kind==4 && bytes && alignment && !(alignment&(alignment-1)) && alignment<=64);
    for(unsigned i=0;i<ARRAY_SIZE(context_objects);i++)if(!context_objects[i].data) {
        context_objects[i].data=malloc(bytes);context_objects[i].bytes=bytes;assert(context_objects[i].data);
        *id=(struct mos_object_id){CONTEXT_NAMESPACE,i,++context_objects[i].generation};return 0;
    }
    return -ENOSPC;
}
int mos_role_object_location(struct mos_object_id id,u64 *address,u64 *bytes,u32 *tier) {
    if(id.namespace==PARKING_NAMESPACE) {
        assert(id.slot<ARRAY_SIZE(parking_objects) && id.generation==parking_objects[id.slot].generation && parking_objects[id.slot].data);
        *address=(uintptr_t)parking_objects[id.slot].data;*bytes=parking_objects[id.slot].bytes;*tier=1;return 0;
    }
    if(id.namespace==CONTEXT_NAMESPACE) {
        if(id.slot>=ARRAY_SIZE(context_objects) || id.generation!=context_objects[id.slot].generation || !context_objects[id.slot].data)return -ESTALE;
        *address=(uintptr_t)context_objects[id.slot].data;*bytes=context_objects[id.slot].bytes;*tier=0;return 0;
    }
    assert(id.slot==moving->id.slot && moving_ready && moving_committed);
    *address=(uintptr_t)move_to;*bytes=moving->bytes;*tier=target_tier;
    /* The real mapper releases the old backing at this MMU fence, before
     * another part may be submitted from the same progress pass. */
    free(move_from);move_from=NULL;
    return 0;
}
static u8 *copy_address(u64 va,u32 bytes) {
    if(moving && va>=moving->va && va-moving->va<=moving->bytes && bytes<=moving->bytes-(va-moving->va))
        return (moving_committed?move_to:move_from)+va-moving->va;
    struct source_object *storage[]={&channel_model->frames,&channel_model->frame_input,&channel_model->metadata,&channel_model->scratch,&channel_model->kv};
    for(unsigned i=0;i<ARRAY_SIZE(storage);i++) {
        struct source_object *o=storage[i];
        if(va>=o->va && va-o->va<=o->bytes && bytes<=o->bytes-(va-o->va))
            return (u8 *)role_va(o->physical)+va-o->va;
    }
    if(va>=channel_model->move_alias && va-channel_model->move_alias<=moving->bytes && bytes<=moving->bytes-(va-channel_model->move_alias))return move_to+va-channel_model->move_alias;
    assert(va>=moving->va && va-moving->va<=moving->bytes && bytes<=moving->bytes-(va-moving->va));
    return (moving_committed?move_to:move_from)+va-moving->va;
}
int mos_native_model_forward_image(const struct mos_native_forward *f,const uint32_t *last,size_t n,
                            void *context,int (*emit)(void *,const struct mos_native_model_op *)) {
    assert(context==channel_model && f!=&channel_model->forward);
    assert(f->ids==channel_model->attention_metadata+SOURCE_INPUT_IDS && f->tokens==channel_model->forward.tokens);
    assert(f->positions==channel_model->attention_metadata+SOURCE_INPUT_POSITIONS && f->slots==channel_model->attention_metadata+SOURCE_INPUT_SLOTS);
    assert(f->lengths==channel_model->attention_metadata+SOURCE_INPUT_LENGTHS && f->qo==channel_model->attention_metadata+SOURCE_INPUT_QO);
    assert(f->indptr==channel_model->attention_metadata && f->indices==channel_model->attention_metadata+SOURCE_ATTN_INDICES);
    assert(f->splits==channel_model->attention_metadata+SOURCE_ATTN_SPLITS && f->uneven==channel_model->attention_metadata+SOURCE_ATTN_UNEVEN);
    assert(f->rows>0 && n==f->outputs && last[n-1]==f->rows-1);
    if(forward_error)return forward_error;
    struct mos_native_model_op op={.kind=1,.source=0x4200000000,.destination=0x4300000000,.copy_bytes=8};
    return emit(context,&op);
}
int mos_native_dma_pushbuffer(const struct mos_native_dma *d,uint32_t *p){memset(p,0,17*4);p[0]=copy_count+1;p[15]=0x200180c0;p[16]=(1U<<26)|(1U<<2)|(1U<<3);assert(copy_count<ARRAY_SIZE(copies));copies[copy_count++]=*d;return 0;}
int mos_native_acquire_pushbuffer(uint64_t p,uint32_t value,uint32_t *out){memset(out,0,6*4);out[0]=0x20050017;out[1]=value;return 0;}
static bool compute_mock;
static unsigned chained;
int mos_native_rebind(const struct mos_native_prepared *p,uint64_t a,uint8_t *b,size_t c,const uint8_t *v,size_t n,const struct mos_native_windows *w,struct mos_native_prepared *out){if(!compute_mock)return -EINVAL;*out=*p;return 0;}
int mos_native_qmd(const struct mos_native_launch *l,uint32_t *q,uint8_t *b,size_t n){if(!compute_mock)return -EINVAL;memset(q,0,96*4);q[9]=9;q[14]=(5U<<20)|(1U<<28)|(1U<<29);q[17]=l->release_value;q[19]=1U<<16;return 0;}
int mos_native_helper_parameters(const struct mos_native_helper *input,struct mos_native_helper_launch *out) {
    memset(out,0,sizeof(*out));out->count=1;out->ranges[0][1]=8;
    memcpy(out->data,&input->bindings[0],8);out->grid[0]=input->rows*(input->kind==MOS_NATIVE_KV?1:3);
    out->grid[1]=out->grid[2]=1;out->block[0]=input->kind==MOS_NATIVE_KV?32:128;
    out->block[1]=input->kind==MOS_NATIVE_KV?4:1;out->block[2]=1;return 0;
}
static unsigned reused_qmd;
int mos_native_qmd_reuse(const uint32_t *prototype,uint64_t bank0,uint32_t release,uint32_t *q,uint8_t *bank,size_t bytes) {
    assert(compute_mock && prototype!=q && prototype[9]&1 && !(prototype[10]&(1U<<16)));
    assert(!(prototype[9]&(1U<<16))); /* Never cache a diagnostic release. */
    memcpy(q,prototype,96*4);q[17]=release;reused_qmd++;return 0;
}
int mos_native_qmd_with_local(const struct mos_native_launch *l,const struct mos_native_local *m,uint32_t *q,uint8_t *b,size_t n){return mos_native_qmd(l,q,b,n);}
int mos_native_requirements(const u8 *data,size_t bytes,const u8 *name,size_t names,struct mos_native_prepared *out) {
    memset(out,0,sizeof(*out));out->local_bytes=32;return 0;
}
int mos_native_local_requirements(u32 per_thread,u32 slots,u64 *bytes) {
    *bytes=(((u64)per_thread*32+511)&~511ULL)*64*2*slots;return 0;
}
int mos_native_local_pushbuffer(const struct mos_native_local *l,uint32_t *p){if(!compute_mock)return -EINVAL;memset(p,0,7*4);return 0;}
int mos_native_pushbuffer_with_windows(uint64_t a,const struct mos_native_windows *w,uint32_t *p){if(!compute_mock)return -EINVAL;memset(p,0,14*4);return 0;}
int mos_native_chain_qmd(uint32_t *q,uint64_t next,uint32_t *child,uint32_t system){assert(compute_mock && q[9]&1 && !(q[10]&(1U<<16)));q[9]&=~1U;q[10]|=(7U<<16)|(1U<<20);q[12]=next>>8;child[14]&=~((1U<<28)|(1U<<29));if(!system)child[19]|=2U<<16;chained++;return 0;}
int mos_native_post(struct mos_native_channel *c,uint64_t p,uint32_t n,uint32_t *release,uint32_t value,uint64_t *ticket){assert(c==&channel_model->channel);assert(n==17*copy_count+6*(copy_count-1));posts++;*ticket=1;return 0;}
int mos_native_poll(struct mos_native_channel *c,uint64_t ticket){
    assert(ticket==1);
    if(completion) {
        for(unsigned i=0;i<copy_count;i++) {
            bool input=copies[i].source>=channel_model->metadata.va &&
                copies[i].source-channel_model->metadata.va<channel_model->metadata.bytes;
            if(copies[i].bytes!=8 || input)
                memcpy(copy_address(copies[i].destination,copies[i].bytes),copy_address(copies[i].source,copies[i].bytes),copies[i].bytes);
        }
        copy_count=0;
    }
    return completion;
}
static void move_until_forward(void) {
    unsigned cycles=0;
    while(source_model.move_stage) {
        unsigned stage=source_model.move_stage;u32 out;
        if(stage==1 || stage==3) {
            moving_ready=false;assert(source_poll(&source_model,&out)==0 && source_model.move_stage==stage);
            moving_ready=true;
        } else {
            completion=0;assert(source_poll(&source_model,&out)==0 && source_model.move_stage==stage);
            completion=1;
        }
        assert(source_poll(&source_model,&out)==0);
        if(stage==3) {free(move_from);move_from=NULL;}
        assert(++cycles<16);
    }
    /* Move completion and compute start are separate owner progress calls. */
    if(!source_model.pending) {
        u32 out;completion=0;assert(source_poll(&source_model,&out)==0);
    }
    assert(source_model.step_queued && source_model.pending);
}
static u64 initialize_test_instance(struct source_instance *model,u64 base) {
    struct mos_native_forward *f=&model->forward;
    static struct source_image native_image;
    native_image=native_fixture_image;native_image.captured_kv=false;
    model->input=&native_image;
    assert(!source_layout_derive(model->input,&model->layout));
    f->layer_count=model->input->layer_count;f->hidden_size=model->input->hidden_size;
    f->intermediate_size=model->input->intermediate_size;f->query_heads=model->input->query_heads;
    f->kv_heads=model->input->kv_heads;f->head_dim=model->input->head_dim;f->vocab_size=model->input->vocab_size;
    f->layers=calloc(f->layer_count,sizeof(*f->layers));assert(f->layers);
    model->live=true;fixture_pool_init(model);
    model->metadata.physical=(uintptr_t)calloc(1,SOURCE_METADATA_BYTES);model->metadata.va=base;
    model->metadata.bytes=SOURCE_METADATA_BYTES;model->metadata.mapped=true;
    model->frame_input=(struct source_object){.allocated=true,.mapped=true,
        .physical=(uintptr_t)calloc(1,(uint64_t)source_stream_frames(model)*(SOURCE_FRAME_BYTES+16)+source_stream_commands(model)+4096),
        .va=base+(1ULL<<30),.bytes=(uint64_t)source_stream_frames(model)*(SOURCE_FRAME_BYTES+16)+source_stream_commands(model)+4096};
    model->frames=(struct source_object){.allocated=true,.mapped=true,.tier=1,
        .physical=(uintptr_t)calloc(1,(uint64_t)source_stream_frames(model)*SOURCE_FRAME_BYTES),
        .va=base+(2ULL<<30),.bytes=(uint64_t)source_stream_frames(model)*SOURCE_FRAME_BYTES};
    model->scratch=(struct source_object){.allocated=true,.mapped=true,.tier=1,
        .physical=(uintptr_t)calloc(1,SOURCE_ATTN_BYTES),.va=base+(3ULL<<30),.bytes=SOURCE_ATTN_BYTES};
    model->attention_metadata=model->scratch.va;
    assert(model->metadata.physical && model->frames.physical && model->frame_input.physical && model->scratch.physical);
    assert(!source_metadata_bind(model));
    return f->qo+ALIGN((SOURCE_REQUESTS+1)*8,4096);
}
/* Exercise two independent caller-owned states through the production native
 * methods. One device lease is shared; no GPU arithmetic is supplied here. */
static unsigned captured_kv_reads;
int m3_gpu_clock_samples(u32 out[12]) {return -ENODEV;}
int m3_gpu_image_domain(struct m3_image_domain *domain) {return -ENODEV;}
int m3_gpu_translate(u64 root,u32 tier,u64 va,u64 *physical,u32 *target_tier) {return -ENODEV;}
int mos_gpu_kv(u32 layer,u64 *k,u64 *v) {
    assert(layer<28);captured_kv_reads++;
    *k=0x2500000000+(u64)layer*0x10000000;*v=*k+0x8000000;return 0;
}
/* An unexpected real object retirement in this metadata-only test is an
 * explicit fence error, never a manufactured successful GPU unmap/free. */
int mos_role_gpu_unmap(u64 ticket){
    return parking_mock && ticket>=parking_ticket(0) && ticket<parking_ticket(ARRAY_SIZE(parking_objects))?parking_unmap_error:-EIO;
}
static unsigned reject_registry_free;
int mos_role_object_free(struct mos_object_id id){
    if(id.namespace==PARKING_NAMESPACE) {
        assert(parking_ready && parking_objects[id.slot].data);
        free(parking_objects[id.slot].data);parking_objects[id.slot].data=NULL;return 0;
    }
    if(id.namespace!=CONTEXT_NAMESPACE)return -EIO;
    if(id.slot>=ARRAY_SIZE(context_objects) || id.generation!=context_objects[id.slot].generation || !context_objects[id.slot].data)return -ESTALE;
    bool engine=context_objects[id.slot].bytes==sizeof(struct engine_instance);
    if((reject_registry_free==1 && engine) || (reject_registry_free==2 && !engine))return -EIO;
    free(context_objects[id.slot].data);context_objects[id.slot].data=NULL;return 0;
}
int mos_role_gpu_va_release(u64 ticket){return -EIO;}
int role_gpu_image_put(void){return -EIO;}
int role_gpu_image_acquire(struct mos_object_id *id,u64 *bytes){return -EIO;}
int role_gpu_image_release(void){return -EIO;}
static void engine_instance_states(void) {
    struct engine_instance *a=NULL,*b=NULL;
    assert(mos_engine_instance_create(&a)==0 && mos_engine_instance_create(&b)==0 && a!=b);
    assert(service_engine==a && mos_engine_instance_create(&a)==-EINVAL);
    assert(mos_engine_path(2)==0 && a->gpu_path==2 && b->gpu_path==0);
    assert(mos_engine_instance_load(a)==0 && mos_engine_instance_load(b)==0);
    struct mos_work wa={.handle={.slot=0},.request=7,.count=3},wb=wa;wb.request=8;
    assert(mos_engine_instance_reserve_budget(a,&wa,role_fixture_input,2)==0);
    assert(mos_engine_instance_reserve_budget(b,&wb,role_fixture_input,2)==0);
    assert(mos_engine_instance_unload(a)==-EBUSY && context_objects[a->owner.slot].data==a);
    assert(mos_engine_instance_submit(a,0,1,&wa)==0 && mos_engine_instance_submit(b,0,1,&wb)==0);
    u32 out=0;assert(mos_engine_instance_poll(b,&out)==1 && out==101 && a->fixture_pending);
    assert(mos_engine_instance_release(b,&wb)==0 && a->fixture_slots[0]);
    assert(mos_engine_instance_unload(b)==0 && service_engine==a);
    assert(mos_engine_instance_poll(a,&out)==1 && out==101);
    assert(mos_engine_instance_release(a,&wa)==0 && mos_engine_instance_unload(a)==0 && !service_engine);
    /* A load rejection with no accepted hardware work can return its RAM;
     * unlike a pending/failed retirement it must not leak one context/retry. */
    b=NULL;assert(mos_engine_instance_create(&b)==0);
    role_fixture_outputs=0;assert(mos_engine_instance_load(b)==-ENODEV);
    assert(mos_engine_instance_unload(b)==0 && !service_engine);role_fixture_outputs=2;
    for(unsigned i=0;i<ARRAY_SIZE(context_objects);i++)assert(!context_objects[i].data);
}
static void instance_kv_bindings(void) {
    struct source_instance *a=calloc(1,sizeof(*a)),*b=calloc(1,sizeof(*b));assert(a && b);
    struct source_image input=native_fixture_image;input.captured_kv=false;
    /* A new family must never reach the old roles/KV allocation path while
     * its independent submitter is unwired, even with a retained Image. */
    input.program_family=1;assert(source_load(a,&input)==-EOPNOTSUPP && !memcmp(a,b,sizeof(*a)));
    input.program_family=~0U;assert(source_load(a,&input)==-EOPNOTSUPP && !memcmp(a,b,sizeof(*a)));
    input.program_family=0;
    assert(source_bind_image(a,&input)==0 && source_bind_image(b,&input)==0);
    u64 bytes=(u64)28*2*SOURCE_KV_REGION; /* each KV half starts on a chunk boundary */
    a->kv=(struct source_object){.allocated=true,.mapped=true,.va=0x6900000000,.bytes=bytes};
    b->kv=(struct source_object){.allocated=true,.mapped=true,.va=a->kv.va+(2ULL<<30),.bytes=bytes};
    struct source_object *banks[]={&a->kv,&b->kv};
    for(unsigned i=0;i<2;i++)bind_object_group(banks[i]);
    for(u32 i=0;i<28;i++) {
        u64 ak,av,bk,bv;assert(source_kv_layer(a,i,&ak,&av)==0 && source_kv_layer(b,i,&bk,&bv)==0);
        assert(ak>=a->kv.va && av+(u64)SOURCE_KV_SLOTS*2048<=a->kv.va+bytes);
        assert(bk>=b->kv.va && bv+(u64)SOURCE_KV_SLOTS*2048<=b->kv.va+bytes);
        assert(bk-ak==(2ULL<<30) && bv-av==(2ULL<<30));
    }
    assert(source_kv_slots(a)==SOURCE_KV_SLOTS && source_kv_slots(b)==SOURCE_KV_SLOTS && !captured_kv_reads);
    u64 k,v;a->kv.bytes=bytes-1;assert(source_kv_layer(a,0,&k,&v)==-EINVAL);
    a->kv.bytes=bytes;assert(source_kv_layer(a,28,&k,&v)==-EINVAL);
    free(a);free(b);
    a=calloc(1,sizeof(*a));input.captured_kv=true;
    assert(source_bind_image(a,&input)==-EOPNOTSUPP && !a->input);free(a);
    captured_kv_reads=0;
}
static void directory_lifetime(void) {
    struct source_instance *m=calloc(1,sizeof(*m));assert(m);
    struct source_image original=native_fixture_image,foreign=native_fixture_image;
    original.captured_kv=foreign.captured_kv=false;
    assert(!source_bind_image(m,&original)&&m->binding_input==&original);
    m->runtime_image=original;m->input=&m->runtime_image;m->descriptor_bound=true;
    /* Re-entering through either alias must retain the original disk/source
     * identity, rather than making the decoded descriptor its own source. */
    assert(!source_bind_image(m,&original)&&m->input==&m->runtime_image);
    assert(!source_bind_image(m,&m->runtime_image)&&m->binding_input==&original);
    assert(source_bind_image(m,&foreign)==-EBUSY&&m->binding_input==&original);
    assert(!mos_role_ram_alloc(4,4096,64,&m->descriptor.id));
    assert(!mos_role_object_location(m->descriptor.id,&m->descriptor.physical,
        &m->descriptor.bytes,&m->descriptor.tier));m->descriptor.allocated=true;
    strcpy(role_va(m->descriptor.physical),"directory-owned-name");
    m->runtime_image.name=role_va(m->descriptor.physical);
    u32 slot=m->descriptor.id.slot;
    m->pending=true;assert(source_unload(m)==-EBUSY&&context_objects[slot].data);m->pending=false;
    m->program[0].object.mapped=true;
    assert(source_unload(m)==-EIO&&context_objects[slot].data&&!strcmp(m->input->name,"directory-owned-name"));
    m->program[0].object.mapped=false;reject_registry_free=2;
    assert(source_unload(m)==-EIO&&m->descriptor.allocated&&context_objects[slot].data);
    assert(!strcmp(m->input->name,"directory-owned-name"));reject_registry_free=0;
    assert(!source_unload(m)&&!m->input&&!m->descriptor_bound&&!context_objects[slot].data);
    /* The outer C context's free can fail after backend teardown. Retrying
     * retirement, or retiring before a descriptor was accepted, has no input. */
    assert(!source_unload(m)&&!m->input&&!m->descriptor.allocated);
    free(m);
    puts("NATIVE_DIRECTORY_LIFETIME_HOST_PASS original_source_alias=1 pending_program_fence_and_failed_free_retains_directory=1 no_gpu_math=1");
}
static void heterogeneous_layouts(void) {
    struct source_instance *a=calloc(1,sizeof(*a)),*b=calloc(1,sizeof(*b));assert(a&&b);
    struct source_image small=native_fixture_image,big=native_fixture_image;
    small.captured_kv=big.captured_kv=false;
    big.program_family=1;big.layer_count=36;big.hidden_size=4096;big.intermediate_size=12288;
    big.query_heads=32;big.kv_heads=8;big.head_dim=128;big.vocab_size=151936;
    big.rows=2048;big.sequence=8192;big.batch=16;big.kv_slots=32769;big.key=3;
    big.attention_maximum=32;
    assert(!source_bind_image(a,&small)&&!source_bind_image(b,&big));
    const struct source_layout *x=source_layout_for(a),*y=source_layout_for(b);
    assert(x->scratch_bytes==SOURCE_SCRATCH_BYTES&&x->metadata_bytes==SOURCE_METADATA_BYTES);
    assert(x->kv_region==SOURCE_KV_REGION&&x->cell_bytes==(native_fixture_layout.cell_bytes));
    assert(x->rows==8192&&y->rows==2048&&x->hidden_bytes==2048&&y->hidden_bytes==8192);
    assert(x->frames==812&&y->frames==8192&&y->cell_bytes==2048&&y->kv_slots==32769);
    assert(y->vllm_metadata==16U*65536U&&x->vllm_metadata==0);
    b->live=true;fixture_pool_init(b);
    struct engine_instance *bound=calloc(1,sizeof(*bound));assert(bound);
    bound->format=MOS_IMAGE_NATIVE;bound->image_key=big.key;bound->model=*b;
    u64 bounds[12];assert(!mos_engine_instance_bounds(bound,bounds));
    /* Whole-prompt admission must not inherit the per-Step row arena. */
    assert(bounds[6]==8191&&bounds[8]==8192&&bounds[11]==2048);
    free(bound);
    struct mos_submission extended={.count=2092,.budget=8};
    assert(!source_admit_check(b,1,&extended));
    extended.count=8191;extended.budget=2;
    assert(source_admit_check(b,1,&extended)==-EINVAL);b->live=false;
    assert(y->scratch_bytes>x->scratch_bytes&&y->kv_region<x->kv_region);
    assert(!strcmp(source_program_role(a,0),"embedding")&&!strcmp(source_program_role(b,0),"vllm_embedding"));
    assert(!strcmp(source_program_role(a,12),"argmax")&&!strcmp(source_program_role(b,12),"vllm_argmax"));
    assert(!source_program_role(b,20));
    struct source_layout preserved=*x,invalid=preserved;struct source_image bad=big;
    bad.query_heads=bad.kv_heads=64;
    assert(source_layout_derive(&bad,&invalid)==-EOPNOTSUPP&&!memcmp(&invalid,&preserved,sizeof(invalid)));
    bad=small;bad.layer_count=SOURCE_FRAME_CAPACITY/SOURCE_KERNELS;
    assert(source_layout_derive(&bad,&invalid)==-EOPNOTSUPP&&!memcmp(&invalid,&preserved,sizeof(invalid)));
    struct mos_work too_many[17]={0};
    assert(source_prefill_quantum(b,1,17,too_many)==-EINVAL);
    struct source_instance *models[]={a,b};
    for(unsigned i=0;i<2;i++) {
        struct source_instance *m=models[i];
        assert(!mos_role_ram_alloc(4,source_layout_for(m)->metadata_bytes,64,&m->metadata.id));
        assert(!mos_role_object_location(m->metadata.id,&m->metadata.physical,&m->metadata.bytes,&m->metadata.tier));
        m->metadata.va=0x6000000000ULL+(u64)i*0x10000000;m->metadata.allocated=true;
        assert(!source_metadata_bind(m));
        assert(m->forward.positions-m->forward.ids==(u64)source_layout_for(m)->rows*8);
        assert(m->forward.indices>=m->metadata.va&&m->forward.indices<m->metadata.va+m->metadata.bytes);
        m->live=true;fixture_pool_init(m);
    }
    assert(b->vllm_metadata>=b->metadata.va&&b->vllm_metadata+16U*65536U<=b->metadata.va+b->metadata.bytes);
    const u32 prompt[]={10,20,30};struct mos_work wa={.handle={.slot=0},.request=701,.count=3},wb=wa;wb.request=702;
    assert(source_prefix(b,0,&wb)==-EOPNOTSUPP&&!b->prefix_owner&&!b->request_data[0].allocated);
    assert(!source_reserve_budget(a,&wa,prompt,2)&&!source_reserve_budget(b,&wb,prompt,2));
    assert(a->owners[0]==701&&b->owners[0]==702&&a->slot[0]!=b->slot[0]);
    assert(!source_release(a,&wa)&&b->owners[0]==702&&!source_release(b,&wb));
    assert(!source_unload(a)&&!source_unload(b));free(a);free(b);
    puts("NATIVE_HETEROGENEOUS_LAYOUT_HOST_PASS same_owner_binary=1 rows=8192/2048 private_KV_metadata=1 family_roles=0/1 no_gpu_math=1");
}
static void instance_states(void) {
    struct source_instance *a=calloc(1,sizeof(*a)),*b=calloc(1,sizeof(*b));
    assert(a && b);
    const struct mos_native_tensor_source tensor_a={.name="weight",.offset=4096+128,.bytes=64};
    const struct mos_native_tensor_source tensor_b={.name="weight",.offset=4096+256,.bytes=64};
    struct source_image image_a=native_fixture_image,image_b=native_fixture_image;
    image_a.captured_kv=image_b.captured_kv=false;
    image_a.tensors=&tensor_a;image_a.tensor_count=1;
    image_b.tensors=&tensor_b;image_b.tensor_count=1;
    assert(source_bind_image(a,NULL)==-EINVAL && !a->input);
    assert(source_bind_image(a,&image_a)==0 && source_bind_image(a,&image_a)==0);
    assert(source_bind_image(b,&image_b)==0 && a->input!=b->input);
    assert(source_bind_image(a,&image_b)==-EBUSY && a->input==&image_a);
    struct source_image invalid=image_a;invalid.program_count=0;
    assert(source_bind_image(a,&invalid)==-EINVAL && a->input==&image_a);
    a->weight_file_offset=b->weight_file_offset=4096;
    a->weights.va=0x6900000000;a->weights.bytes=8192;
    b->weights.va=0x7900000000;b->weights.bytes=8192;
    a->weights.allocated=a->weights.mapped=b->weights.allocated=b->weights.mapped=true;
    a->weights.tier=b->weights.tier=1;
    assert(!mos_image_weight_plan(8192,4096,8192,sizeof(struct source_object),&a->weight_plan));
    assert(!mos_image_weight_plan(8192,4096,8192,sizeof(struct source_object),&b->weight_plan));
    bind_object_group(&a->weights);bind_object_group(&b->weights);
    assert(source_tensor(a,"weight")==0x6900000080 && source_tensor(b,"weight")==0x7900000100);
    assert(!source_tensor(a,"missing") && !source_tensor(b,"missing"));
    u64 meta_a=initialize_test_instance(a,0x4500000000);
    u64 meta_b=initialize_test_instance(b,0x5500000000);
    struct mos_native_model_op op={.kind=2,.destination=meta_a,.copy_bytes=4,.parameters={1,2,3,4}};
    assert(source_emit(NULL,&op)==-EINVAL);
    assert(source_emit(a,&op)==0);
    assert(source_emit(b,&op)==-EINVAL); /* Another Instance's VA is not a binding. */
    op.destination=meta_b;op.parameters[0]=9;assert(source_emit(b,&op)==0);
    assert(*(u8 *)source_meta_cpu(a,meta_a)==1 && *(u8 *)source_meta_cpu(b,meta_b)==9);
    struct mos_work wa={.handle={.slot=0},.request=7,.count=3},wb=wa;
    u32 pa[]={10,20,30},pb[]={40,50,60},out;
    assert(source_reserve_budget(a,&wa,pa,2)==0);
    assert(source_reserve_budget(b,&wb,pb,2)==0);
    assert(a->reserved_slots==source_kv_charge(4) && b->reserved_slots==source_kv_charge(4));
    assert(source_prefill_quantum(a,2,1,&wa)==2);
    assert(source_prefill_quantum(b,3,1,&wb)==3);
    completion=0;
    assert(source_submit(a,0,1,&wa)==0 && a->pending && !b->pending);
    assert(source_submit(b,0,1,&wb)==-EBUSY && !b->lease && !b->pending);
    assert(channel_model==a && a->quantum==2 && b->quantum==3);
    assert(source_poll(b,&out)==-EINVAL); /* Cannot consume the other ticket. */
    assert(source_release(a,&wa)==-EBUSY);
    assert(source_release(b,&wb)==0 && a->reserved_slots==source_kv_charge(4) && !b->reserved_slots);
    assert(a->owners[0]==7 && !b->owners[0] && a->prompt[0][0]==10);
    *(u64 *)source_meta_cpu(a,a->forward.tokens)=101;
    assert(source_poll(a,&out)==0 && a->positions[0]==0);
    completion=1;channel_release_busy=1;out=77;
    assert(source_poll(a,&out)==0 && out==77 && a->step_queued && channel_held);
    assert(source_release(a,&wa)==-EBUSY);
    assert(source_poll(a,&out)==1 && out==101);
    assert(a->positions[0]==2 && !b->positions[0] && !channel_held);
    assert(source_reserve_budget(b,&wb,pb,2)==0);
    completion=0;assert(source_submit(b,0,1,&wb)==0 && channel_model==b);
    assert(a->slot[0][0] && a->prompt[0][0]==10 && b->prompt[0][0]==40);
    *(u64 *)source_meta_cpu(b,b->forward.tokens)=202;
    completion=1;assert(source_poll(b,&out)==1 && out==202 && b->positions[0]==3);
    /* First Instance resumes its own partial prefill after device handoff. */
    wa.position=2;completion=0;assert(source_submit(a,0,1,&wa)==0 && channel_model==a);
    assert(*(u64 *)source_meta_cpu(a,a->forward.ids)==30);
    assert(*(u64 *)source_meta_cpu(b,b->forward.ids)==40);
    completion=1;assert(source_poll(a,&out)==1 && out==101 && a->positions[0]==3);
    assert(source_release(a,&wa)==0 && b->reserved_slots==source_kv_charge(4) && b->slot[0][0]);
    assert(source_release(b,&wb)==0 && !channel_held);
    free(role_va(a->scratch.physical));free(role_va(a->metadata.physical));free(role_va(a->frames.physical));free(role_va(a->frame_input.physical));free(a->forward.layers);free(a);
    free(role_va(b->scratch.physical));free(role_va(b->metadata.physical));free(role_va(b->frames.physical));free(role_va(b->frame_input.physical));free(b->forward.layers);free(b);
    channel_model=NULL;completion=posts=0;
}
/* Reject a full graph before publication; allow the larger LoRA Image to
 * stage its complete stream without changing ordinary serving capacity. */
static void training_private_capacity(void) {
    unsigned before=posts;compute_mock=true;
    for(unsigned training=0;training<2;training++) {
        struct source_instance *model=calloc(1,sizeof(*model));assert(model);
        model->training_programs=training;initialize_test_instance(model,0x6500000000);
        assert(source_stream_frames(model)==(training?SOURCE_TRAINING_FRAMES:SOURCE_FRAMES));
        assert(source_stream_commands(model)==(training?2U*SOURCE_COMMAND_BYTES:SOURCE_COMMAND_BYTES));
        assert(source_qmd_offset(model,0)==(u64)source_stream_frames(model)*SOURCE_CONSTANT_BYTES);
        model->program[0].ready=true;model->program[0].entry.constant0_bytes=1024;
        struct mos_native_model_op kernel={.kind=0,.role=0};
        for(unsigned i=0;i<source_stream_frames(model);i++)assert(source_emit(model,&kernel)==0);
        assert(source_emit(model,&kernel)==-ENOSPC && !model->pending && posts==before);
        assert(source_reset_stream(model)==0 && !model->ops && !model->frames_used);
        free(role_va(model->metadata.physical));free(role_va(model->frame_input.physical));
        free(role_va(model->frames.physical));free(role_va(model->scratch.physical));free(model->forward.layers);free(model);
    }
    compute_mock=false;
}
/* Structural owner test only; actual QMD encodings have independent Rust
 * contract checks, and this mock cannot qualify GPU dependency ordering. */
static void adjacent_compute_dependencies(void) {
    struct source_instance *model=calloc(1,sizeof(*model));assert(model);
    initialize_test_instance(model,0x6500000000);assert(source_reset_stream(model)==0);
    model->program[0].ready=true;model->program[0].entry.constant0_bytes=1024;
    struct mos_native_model_op kernel={.kind=0,.role=0};
    compute_mock=true;chained=0;reused_qmd=0;
    assert(source_emit(model,&kernel)==0 && model->words==14 && model->release==1);
    assert(source_emit(model,&kernel)==0 && model->words==14 && model->release==2 && chained==1);
    u32 *first=source_frame_qmd(model,0),*second=source_frame_qmd(model,1);
    assert(!(first[9]&1) && first[12]==(model->frames.va+source_qmd_offset(model,1))>>8 && second[9]&1);
    assert((first[19]>>16&3)==1 && (second[19]>>16&3)==3);
    assert(first[14]&(1U<<28));assert(!(second[14]&(1U<<28)));
    assert(first[14]&(1U<<29));assert(!(second[14]&(1U<<29)));
    assert(reused_qmd==1 && first[17]==1 && second[17]==2);
    assert(model->program[0].qmd[0].words[9]&1); /* Pristine cache survives live chaining. */
    assert(!(model->program[0].qmd[0].words[10]&(1U<<16)));
    struct mos_native_model_op copy={.kind=1,.source=0x4200000000,.destination=0x4300000000,.copy_bytes=8};
    assert(source_emit(model,&copy)==0 && model->words==37 && !model->chainable);
    assert(source_emit(model,&kernel)==0 && model->words==57 && chained==1);
    assert(source_emit(model,&kernel)==0 && model->words==57 && chained==2);
    assert(second[9]&1); /* The kernel before a copy keeps its actual release. */
    model->program[0].entry.local_bytes=32;model->local.allocated=model->local.mapped=true;
    assert(source_emit(model,&kernel)==0 && model->words==86 && model->chainable && model->local_bound);
    model->program[0].entry.local_bytes=0;
    assert(source_emit(model,&kernel)==0 && model->words==86 && chained==3);
    assert(source_emit(model,&kernel)==0 && model->words==86 && chained==4);
    model->program[0].entry.local_bytes=32;
    assert(source_emit(model,&kernel)==0 && model->words==86 && chained==5);
    assert(source_reset_stream(model)==0 && !model->chainable && !model->local_bound);
    /* Each new Step publishes its own first bind, including after another
     * Instance could have used the shared channel. The second local launch
     * adds no rebind/root words and still has a real completion dependency. */
    assert(source_emit(model,&kernel)==0 && model->words==23 && model->local_bound);
    assert(source_emit(model,&kernel)==0 && model->words==23 && chained==6);
    model->program[0].entry.local_bytes=0;
    assert(source_reset_stream(model)==0 && !model->local_bound);
    assert(source_emit(model,&kernel)==0 && model->words==14 && chained==6);
    /* GPU split metadata uses a device barrier; RAM-resident private KV
     * still requires a system barrier. Argmax retains system visibility. */
    for(unsigned i=0;i<2;i++) {
        unsigned role=i?MOS_NATIVE_KV_ROLE:MOS_NATIVE_METADATA_ROLE;
        model->program[role]=model->program[0];
        model->kv.allocated=true;model->kv.tier=0;
        assert(source_reset_stream(model)==0);
        kernel.role=role;assert(source_emit(model,&kernel)==0 && model->chain_system==(bool)i);
        kernel.role=0;assert(source_emit(model,&kernel)==0);
        assert(((source_frame_qmd(model,1))[19]>>16&3)==(i?1:3));
    }
    /* Unified profiling leaves kernel release/dependency descriptors alone. */
    assert(source_reset_stream(model)==0);model->profile_step=true;
    assert(source_emit(model,&kernel)==0 && source_emit(model,&kernel)==0);
    first=source_frame_qmd(model,0);second=source_frame_qmd(model,1);
    assert(!(first[9]&1) && (second[9]&1));
    assert(!((first[9]|second[9])&(1U<<16)));
    /* Kernel-time profiling, its own control, stamps each kernel's completion
     * with release1 (four words, no membar) at its frame's slot. */
    assert(source_reset_stream(model)==0);model->kernel_times=true;
    assert(source_emit(model,&kernel)==0 && source_emit(model,&kernel)==0);
    first=source_frame_qmd(model,0);second=source_frame_qmd(model,1);
    assert(!(first[9]&1) && (second[9]&1));
    assert((first[9]&(1U<<16)) && (second[9]&(1U<<16)) && !((first[9]|second[9])&(0xfU<<17)));
    assert(((u64)(first[25]&0x1ffffffU)<<32|first[24])==source_stamp_va(model) && first[26]==1);
    assert(((u64)(second[25]&0x1ffffffU)<<32|second[24])==source_stamp_va(model)+16 && second[26]==2);
    assert(model->frame_role[0]==kernel.role && model->frame_role[1]==kernel.role);
    /* Phase receipts use adjacent completions only. A missing or reversed
     * stamp invalidates its interval and the next, rather than assigning
     * the unknown gap to the following kernel. Legacy totals stay intact. */
    assert(source_emit(model,&kernel)==0 && source_emit(model,&kernel)==0);
    source_profile_control(model,1);model->forward.phase=0;model->gpu_start=100;
    const u64 missing[]={110,0,150,170};
    for(unsigned i=0;i<4;i++)((u64 *)source_stamps(model))[i*2+1]=missing[i];
    source_kernel_times(model);
    assert(model->role_phase_valid[0][kernel.role]==2 && model->role_phase_invalid[0][kernel.role]==2);
    assert(model->role_phase_ns[0][kernel.role]==30 && !model->role_phase_valid[1][kernel.role]);
    assert(model->role_launches[kernel.role]==3 && model->role_ns[kernel.role]==70);
    model->forward.phase=1;model->gpu_start=200;
    const u64 reversed[]={210,230,220,260};
    for(unsigned i=0;i<4;i++)((u64 *)source_stamps(model))[i*2+1]=reversed[i];
    source_kernel_times(model);
    assert(model->role_phase_valid[1][kernel.role]==2 && model->role_phase_invalid[1][kernel.role]==2);
    assert(model->role_phase_ns[1][kernel.role]==30 && model->role_phase_ns[0][kernel.role]==30);
    source_profile_control(model,2);
    assert(!model->role_phase_valid[0][kernel.role] && !model->role_phase_invalid[1][kernel.role]);
    assert(!model->role_phase_ns[0][kernel.role] && !model->role_ns[kernel.role]);
    model->forward.phase=0;
    model->kernel_times=false;
    model->profile_step=false;
    assert(!source_reset_stream(model));
    /* The three upstream helper launches are separate, chainable kernels. */
    const u32 chained_roles[]={MOS_NATIVE_QK_ROLE,MOS_NATIVE_ROPE_ROLE,MOS_NATIVE_KV_ROLE};
    for(unsigned i=0;i<3;i++) model->program[chained_roles[i]]=model->program[0];
    assert(!source_reset_stream(model));
    for(unsigned i=0;i<3;i++) {
        kernel.role=chained_roles[i];assert(!source_emit(model,&kernel));
    }
    assert(model->frames_used==3 && model->ops==3);
    compute_mock=false;copy_count=0;
    free(role_va(model->scratch.physical));free(role_va(model->metadata.physical));free(role_va(model->frames.physical));
    free(role_va(model->frame_input.physical));free(model->forward.layers);free(model);
}
/* CPU reuse contract only: real model/token, Move and completion gates remain
 * in the canonical GPU suite. Simulate mutated GPU QMDs in separate backing. */
static void prepared_compute_reuse(void) {
    struct source_instance *model=calloc(1,sizeof(*model));assert(model);
    initialize_test_instance(model,0x6500000000);
    model->count=1;model->last[0]=0;model->forward.rows=model->forward.outputs=1;
    struct mos_native_forward f=model->forward;
    model->program[0].ready=true;model->program[0].entry.constant0_bytes=1024;
    model->program[0].entry.local_bytes=32;model->local.allocated=model->local.mapped=true;
    struct mos_native_model_op kernel={.kind=0,.role=0};
    struct mos_native_model_op input={.kind=1,.source=model->metadata.va,
        .destination=model->scratch.va,.copy_bytes=8};
    compute_mock=true;copy_count=0;
    assert(source_reset_stream(model)==0 && source_emit(model,&input)==0);
    unsigned pw=model->words,po=model->ops,pr=model->release;
    assert(source_emit(model,&kernel)==0 && source_emit(model,&kernel)==0);
    source_compute_cache_save(model,&f,pw,po,pr,0,0);assert(model->compiled.valid && model->compiled.local_bound);
    unsigned end_words=model->words,end_release=model->release;
    u32 cpu_qmd[96];memcpy(cpu_qmd,source_frame_qmd(model,0),sizeof(cpu_qmd));
    memset(role_va(model->frames.physical),0xa5,model->frames.bytes);
    assert(source_reset_stream(model)==0 && !model->local_bound);input.copy_bytes=16;assert(source_emit(model,&input)==0);
    source_commands(model)[8]=16; /* Current prefix length, not the retained prefix. */
    *(u32 *)role_va(model->metadata.physical)=77;
    assert(source_compute_cache_reuse(model,&f) && model->local_bound);
    assert(source_commands(model)[8]==16 && *(u32 *)role_va(model->metadata.physical)==77);
    assert(model->words==end_words && model->release==end_release && model->frames_used==2);
    assert(!memcmp(cpu_qmd,source_frame_qmd(model,0),sizeof(cpu_qmd)));
    assert(!memcmp(source_commands(model)+pw,model->compiled.push,model->compiled.words*4));
    assert(source_reset_stream(model)==0 && source_emit(model,&input)==0);
    f.head+=64;assert(!source_compute_cache_reuse(model,&f));f=model->forward;
    model->last[0]=1;assert(!source_compute_cache_reuse(model,&f));model->last[0]=0;
    assert(source_emit(model,&input)==0 && !source_compute_cache_reuse(model,&f));
    assert(source_reset_stream(model)==0 && source_emit(model,&input)==0);
    model->profiling=model->profile_step=true;
    assert(!source_compute_cache_reuse(model,&f)); /* Old uncounted preparation. */
    u64 prefix_bytes=model->times[MOS_PROFILE_DMA_BYTES],prefix_acquires=model->times[MOS_PROFILE_ACQUIRES];
    assert(source_emit(model,&kernel)==0);
    struct mos_native_model_op middle=input;middle.copy_bytes=32;
    assert(source_emit(model,&middle)==0 && source_emit(model,&kernel)==0);
    source_compute_cache_save(model,&f,pw,po,pr,prefix_bytes,prefix_acquires);
    assert(model->compiled.valid && model->compiled.profiled);
    assert(model->compiled.copy_bytes==32 && model->compiled.acquires==3);
    assert(source_reset_stream(model)==0 && source_emit(model,&input)==0);
    u64 kernels=model->times[MOS_PROFILE_KERNELS],copies=model->times[MOS_PROFILE_DMA_BYTES],acquires=model->times[MOS_PROFILE_ACQUIRES];
    assert(source_compute_cache_reuse(model,&f));
    assert(model->times[MOS_PROFILE_KERNELS]==kernels+2 && model->times[MOS_PROFILE_DMA_BYTES]==copies+32 && model->times[MOS_PROFILE_ACQUIRES]==acquires+3);
    assert(!(source_frame_qmd(model,0)[9]&(1U<<16))); /* No diagnostic QMD retained. */
    assert(source_reset_stream(model)==0 && source_emit(model,&input)==0);
    assert(source_compute_cache_reuse(model,&f));
    source_profile_control(model,1);assert(!model->compiled.valid);
    model->profiling=model->profile_step=false;
    assert(source_emit(model,&kernel)==0 && !model->compiled.valid && !model->frame_constants_ready);
    struct mos_native_model_op write={.kind=2,.destination=model->metadata.va,.copy_bytes=4,.parameters={1,2,3,4}};
    assert(source_emit(model,&write)==0 && model->round_cpu_write);
    source_compute_cache_save(model,&f,pw,po,pr,0,0);assert(!model->compiled.valid);
    compute_mock=false;copy_count=0;
    free(role_va(model->scratch.physical));free(role_va(model->metadata.physical));free(role_va(model->frames.physical));
    free(role_va(model->frame_input.physical));free(model->forward.layers);free(model);
}
static void instance_mapping_bounds(void) {
    struct source_instance *a=calloc(1,sizeof(*a)),*b=calloc(1,sizeof(*b));assert(a && b);
    a->va_lease=1;a->va_base=0x4200000000;a->va_bytes=6ULL<<30;
    b->va_lease=2;b->va_base=a->va_base+a->va_bytes;b->va_bytes=6ULL<<30;
    a->move_va=a->va_base+a->va_bytes-(2ULL<<30);
    b->move_va=b->va_base+b->va_bytes-(2ULL<<30);
    struct source_object object={.bytes=4096,.physical=4096};
    assert(source_map(a,&object,b->va_base)==-EINVAL);
    assert(source_map(b,&object,a->va_base)==-EINVAL);
    assert(source_map(a,&object,a->move_va)==-EINVAL);
    assert(source_map(a,&object,a->move_va-2048)==-EINVAL);
    assert(source_map(a,&object,a->va_base)==-EIO); /* Reached the mock MMU. */
    a->va_lease=0;assert(source_map(a,&object,a->va_base)==-EINVAL);
    u64 total=0;assert(source_va_add(&total,4096)==0 && total==8191);
    total=~0ULL-4096;assert(source_va_add(&total,4096)==-EOVERFLOW);
    assert(source_va_add(&total,~0ULL)==-EINVAL);
    free(a);free(b);
}
static void parking_states(unsigned parts) {
    struct source_instance *model=calloc(1,sizeof(*model));assert(model);
    initialize_test_instance(model,0x6500000000);
    model->va_lease=1;model->va_base=0x6500000000;model->va_bytes=0x500000000;
    model->move_va=0x6a00000000;model->placement.vram_bytes=~0ULL;
    parking_mock=true;parking_ready=true;
    for(unsigned i=0;i<ARRAY_SIZE(parking_objects);i++) {
        struct source_object *o=source_working_object(model,i);
        if(o->allocated)free(role_va(o->physical));
        u64 bytes=i==2?2ULL<<20:8192;
        *o=(struct source_object){.physical=(uintptr_t)calloc(1,bytes),.bytes=bytes,
            .va=model->va_base+(u64)i*(4ULL<<20),.map=parking_ticket(i),.tier=1,.allocated=true,.mapped=true,
            .id={PARKING_NAMESPACE,i,++parking_objects[i].generation}};
        parking_objects[i].data=role_va(o->physical);parking_objects[i].bytes=bytes;
        assert(o->physical);memset(role_va(o->physical),0xa5,bytes);bind_object_group(o);
    }
    assert(!mos_image_weight_plan((u64)parts*8192,4096,8192,sizeof(struct source_object),&model->weight_plan));
    if(model->weight_plan.metadata_bytes) {
        u64 bytes=ALIGN(model->weight_plan.metadata_bytes,4096);
        model->weight_storage=(struct source_object){.physical=(uintptr_t)calloc(1,bytes),.bytes=bytes,.allocated=true};
        assert(model->weight_storage.physical);
    }
    moving_capacity=8192;
    for(u32 i=0;i<source_weight_count(model);i++) {
        struct source_object *o=source_weight_part(model,i);
        *o=(struct source_object){.id={.namespace=1,.slot=20+i,.generation=1},
            .physical=(uintptr_t)malloc(8192),.bytes=8192,.va=0x6900000000+(u64)i*8192,
            .map=97+i,.tier=1,.allocated=true,.mapped=true};
        assert(o->physical);bind_object_group(o);
        for(unsigned j=0;j<o->bytes;j++)((u8 *)role_va(o->physical))[j]=(i*17+j*13+1);
    }
    assert(source_weight_address(model,model->weight_file_offset,source_weight_bytes(model))==model->weights.va);
    struct source_object *program=&model->program[0].object;
    *program=(struct source_object){.physical=(uintptr_t)malloc(4096),.bytes=4096,.tier=1,.allocated=true,.mapped=true};
    memset(role_va(program->physical),0x5a,program->bytes);u64 program_physical=program->physical;
    model->owners[0]=7;assert(source_placement_post(model,0,1)==-EBUSY);model->owners[0]=0;
    assert(source_placement_post(model,0,0)==-EINVAL);
    for(unsigned resident=0;resident<2;resident++) {
        u64 step=resident+1;
        assert(source_placement_post(model,resident,step)==0);
        if(!resident) {
            /* A rejected unmap keeps its object/channel/lifecycle reachable;
             * the error receipt must not turn it into pending or success. */
            parking_unmap_error=-EIO;
            assert(source_placement_poll(model,step)==-EIO);
            assert(model->placement_queued&&!model->placement_storage_phase&&channel_held);
            assert(model->kv.allocated&&model->kv.mapped&&parking_objects[0].data);
            parking_unmap_error=0;
        }
        assert(source_placement_poll(model,step+1)==-ESTALE);
        assert(source_placement_post(model,resident,step+2)==-EBUSY);
        unsigned cycles=0;int rc;
        do {
            unsigned stage=model->move_stage;
            if(model->placement_storage_phase) {
                parking_ready=false;assert(source_placement_poll(model,step)==0 && model->placement_storage_phase);
                parking_ready=true;
            } else if(stage==1 || stage==3) {
                moving_ready=false;assert(source_placement_poll(model,step)==0 && model->move_stage==stage);
                moving_ready=true;
            } else if(stage==2) {
                completion=0;assert(source_placement_poll(model,step)==0 && model->move_stage==stage);
                completion=1;
            }
            rc=source_placement_poll(model,step);assert(rc==0 || rc==1);

            assert(++cycles<64);
        } while(!rc);
        assert(model->weights.tier==resident && model->retained==!resident);
        assert(!channel_held && !model->placement_queued && !model->pending && !model->move_stage);
        for(unsigned i=0;i<ARRAY_SIZE(parking_objects);i++) {
            struct source_object *o=source_working_object(model,i);
            assert(o->allocated==resident && o->mapped==resident && o->va==model->va_base+(u64)i*(4ULL<<20));
            if(resident)for(unsigned j=0;j<o->bytes;j++)assert(((u8 *)role_va(o->physical))[j]==0xcc);
            else assert(!o->physical && !o->resident.flags);
        }
        for(u32 i=0;i<source_weight_count(model);i++) {
            struct source_object *o=source_weight_part(model,i);
            assert(o->tier==resident && o->va==model->weights.va+(u64)i*8192);
            for(unsigned j=0;j<o->bytes;j++)assert(((u8 *)role_va(o->physical))[j]==(u8)(i*17+j*13+1));
        }
        assert(source_weight_address(model,model->weight_file_offset,source_weight_bytes(model))==model->weights.va);
        u64 inventory[MOS_STORAGE_WORDS];assert(!source_storage_snapshot(model,inventory));
        assert(inventory[resident?MOS_STORAGE_WEIGHTS_VRAM:MOS_STORAGE_WEIGHTS_RAM]==source_weight_bytes(model));
        assert(program->physical==program_physical && program->tier==1);
        for(unsigned j=0;j<program->bytes;j++)assert(((u8 *)role_va(program->physical))[j]==0x5a);
        assert(!model->compiled.valid && !model->frame_constants_ready);
        assert(source_placement_poll(model,step)==-ESTALE);
        assert(source_placement_post(model,resident,step)==-ESTALE);
    }
    for(unsigned i=0;i<ARRAY_SIZE(parking_objects);i++){free(parking_objects[i].data);parking_objects[i].data=NULL;}
    moving_capacity=~0ULL;
    for(u32 i=0;i<source_weight_count(model);i++)free(role_va(source_weight_part(model,i)->physical));
    if(model->weight_storage.allocated)free(role_va(model->weight_storage.physical));
    free(role_va(program->physical));free(role_va(model->metadata.physical));
    free(role_va(model->frame_input.physical));free(model->forward.layers);free(model);
    parking_mock=false;channel_model=NULL;moving=NULL;move_to=NULL;completion=posts=copy_count=0;
}
#ifdef KERNEL_REGISTRY_TEST
void mos_panic(void){abort();}
void rust_eh_personality(void){}
static void finish_registered(u64 id) {
    unsigned count=0;struct mos_handle last={0};
    for(unsigned round=0;round<32 && count<2;round++) {
        struct mos_event events[64];
        int n=id==mos_instance_default()?mos_advance(events):mos_advance_for(id,events);
        assert(n>=0);
        for(int i=0;i<n;i++) {
            assert(events[i].session==9 && events[i].request==7 && events[i].token==101+count);
            int rc=id==mos_instance_default()?mos_ack(9,events[i].handle,0):mos_ack_for(id,9,events[i].handle,0);
            assert(rc==0);last=events[i].handle;count++;
        }
    }
    assert(count==2);
    /* The last token ACK moves Completing->Done. The transport reference
     * remains live until its separate final retirement ACK. */
    struct mos_accounting stats;assert(mos_stats_for(id,&stats)==0 && stats.live==1);
    int rc=id==mos_instance_default()?mos_ack(9,last,0):mos_ack_for(id,9,last,0);
    assert(rc==0);
}
static void kernel_registry_states(void) {
    assert(mos_init(0)==0 && mos_init(0)==-EBUSY);
    u64 a=mos_instance_default(),b=0;assert(a);
    const char *public_name=mos_instance_model_name(a);assert(public_name&&*public_name);
    assert(mos_instance_image_key(a)==1ULL);
    assert(mos_instance_create(99,0,&b)==-EINVAL && !b);
    assert(mos_instance_create(1ULL,0,&b)==0 && b && b!=a);
    assert(mos_instance_is_native(a)&&mos_instance_is_native(b)&&!mos_instance_is_native(0));
    struct mos_instance_info info;assert(mos_instance_next(0,&info)==1 && info.id==b && info.image==1ULL);
    assert(mos_instance_next(b,&info)==1 && info.id==a && info.image==1ULL);
    assert(mos_instance_next(a,&info)==0);
    struct mos_ready_work ready={.prefill=1};
    assert(mos_instance_gather_ready(a,NULL,0)==-EINVAL);
    assert(mos_instance_gather_ready(0,&ready,0)==-ESTALE);
    /* The fixture Image declares no gather delay; both Instances post
     * immediately through the actual Rust/C scheduling entrypoint. */
    assert(mos_instance_gather_ready(a,&ready,0)==1);
    assert(mos_instance_gather_ready(b,&ready,0)==1);
    u64 rejected=0;role_fixture_outputs=0;
    assert(mos_instance_create(1ULL,0,&rejected)<0 && !rejected);role_fixture_outputs=2;
    assert(mos_instance_next(0,&info)==1 && info.id==b);
    /* A failed engine retirement OR rejected metadata free must retain a
     * discoverable failed owner, which can be retried without losing a lease. */
    for(unsigned failure=1;failure<=2;failure++) {
        role_fixture_outputs=0;reject_registry_free=failure;
        assert(mos_instance_create(1ULL,0,&rejected)<0 && !rejected);
        assert(mos_instance_next(0,&info)==1 && info.state==4 && info.image==1ULL);
        u64 failed=info.id;struct mos_accounting unavailable;
        assert(mos_stats_for(failed,&unavailable)==-EIO);
        u64 management[3]={91,92,93};
        assert(mos_management_for(failed,management)==-EIO&&management[0]==91&&management[1]==92&&management[2]==93);
        assert(mos_instance_destroy(failed)==-EIO);
        assert(mos_instance_next(0,&info)==1 && info.id==failed);
        reject_registry_free=0;role_fixture_outputs=2;
        assert(mos_instance_destroy(failed)==0);
        assert(mos_instance_next(0,&info)==1 && info.id==b);
    }
    struct mos_handle ha,hb;struct mos_accounting stats;
    assert(mos_admit(9,7,role_fixture_input,3,2,0,&ha)==0);
    assert(mos_admit_for(b,9,7,role_fixture_input,3,2,0,&hb)==0);
    u64 ma[3]={0},mb[3]={0},unchanged[3]={91,92,93};
    assert(mos_management_for(a,ma)==0&&ma[0]==1&&ma[1]==1&&ma[2]==0);
    assert(mos_management_for(b,mb)==0&&mb[0]==1&&mb[1]==1&&mb[2]==0);
    assert(mos_management_for(b,NULL)==-EINVAL);
    u64 physical_inventory[MOS_STORAGE_WORDS];for(unsigned i=0;i<MOS_STORAGE_WORDS;i++)physical_inventory[i]=91;
    assert(mos_instance_storage(a,NULL)==-EINVAL);
    assert(mos_instance_storage(0,physical_inventory)==-ESTALE);
    assert(mos_instance_storage(a,physical_inventory)==-EOPNOTSUPP);
    for(unsigned i=0;i<MOS_STORAGE_WORDS;i++)assert(physical_inventory[i]==91);
    assert(mos_management_for(0,unchanged)==-ESTALE&&unchanged[0]==91&&unchanged[1]==92&&unchanged[2]==93);
    assert(ha.slot==hb.slot && ha.generation==hb.generation);
    assert(mos_instance_destroy(b)==-EBUSY);
    finish_registered(b);
    assert(mos_management_for(b,mb)==0&&mb[0]==1&&mb[1]==0&&mb[2]==0);
    assert(mos_management_for(a,ma)==0&&ma[0]==1&&ma[1]==1&&ma[2]==0);
    mos_stats(&stats);assert(stats.live==1);
    assert(mos_stats_for(b,&stats)==0 && !stats.live);
    assert(mos_stop_for(b)==0 && mos_instance_destroy(b)==0);
    assert(mos_stats_for(b,&stats)==-ESTALE);
    assert(mos_management_for(b,unchanged)==-ESTALE&&unchanged[0]==91&&unchanged[1]==92&&unchanged[2]==93);
    finish_registered(a);
    assert(mos_stop()==0 && !service_engine);
    assert(mos_instance_model_name(a)==public_name&&mos_engine_native_model_name()==public_name);
    assert(mos_engine_native_model_key()==1ULL);
    assert(mos_reload()==0 && mos_instance_default()==a);
    assert(mos_instance_model_name(a)==public_name&&mos_engine_native_model_name()==public_name);
    assert(mos_admit(9,7,role_fixture_input,3,2,0,&ha)==0);finish_registered(a);
    assert(mos_stop()==0);reject_registry_free=2;
    assert(mos_instance_destroy(a)==-EIO&&mos_instance_default()==a);
    assert(mos_instance_model_name(a)==public_name&&mos_engine_native_model_key()==1ULL);
    reject_registry_free=0;
    assert(mos_instance_destroy(a)==0 && !mos_instance_default());
    assert(!mos_instance_model_name(a)&&!mos_instance_image_key(a));
    assert(mos_stats_for(a,&stats)==-ESTALE && mos_instance_next(0,&info)==0);
    assert(mos_init(0)==0);u64 newer=mos_instance_default();assert(newer>a && newer>b);
    assert(mos_stop()==0 && mos_instance_destroy(newer)==0);
    /* Adoption and the factory use the prepared input's key/identity/envelope,
     * without a generated Rust Image. No GPU arithmetic is exercised. */
    struct engine_instance *adopted=NULL;assert(!mos_engine_instance_create(&adopted));
    char input_name[]="CPU-adopted-input";
    struct source_image actual=native_fixture_image;actual.key=9;actual.name=input_name;
    actual.batch=2;actual.rows=16;actual.sequence=16;actual.output=15;actual.kv_slots=33;
    adopted->image_key=actual.key;adopted->model.input=&actual;adopted->model.live=true;
    assert(!source_layout_derive(&actual,&adopted->model.layout));
    u64 labels[11],held[11];for(unsigned i=0;i<11;i++)labels[i]=held[i]=0xdeadbeef;
    role_fixture_outputs=0;assert(mos_engine_instance_identity(adopted,labels)==-EBUSY&&!memcmp(labels,held,sizeof(labels)));
    u64 prepared=99;assert(mos_instance_adopt(9,adopted,0,&prepared)==-EBUSY&&!prepared);
    role_fixture_outputs=2;
    assert(mos_instance_adopt(3,adopted,0,&prepared)==-EINVAL&&!prepared);
    assert(!mos_engine_instance_identity(adopted,labels)&&labels[0]==9&&labels[8]==9&&labels[4]==1);
    char too_long[257];memset(too_long,'x',256);too_long[256]=0;
    actual.name=too_long;
    assert(mos_instance_adopt(9,adopted,0,&prepared)==-EINVAL&&!prepared&&context_objects[adopted->owner.slot].data==adopted);
    actual.name=input_name;
    assert(!mos_instance_adopt(9,adopted,0,&prepared)&&prepared>newer);
    assert(mos_instance_next(0,&info)==1&&info.id==prepared&&info.image==9);
    assert(!strcmp(mos_instance_model_name(prepared),actual.name));
    memset(input_name,'x',sizeof(input_name)-1);
    assert(!strcmp(mos_instance_model_name(prepared),"CPU-adopted-input"));
    u64 actual_bounds[12];assert(!mos_engine_instance_bounds(adopted,actual_bounds));
    /* Owned engine metadata and declared per-Request capacity are separate;
     * neither is a claim that future Request backing is already physical. */
    assert(actual_bounds[0]==actual_bounds[2]+2*actual_bounds[4]);
    assert(actual_bounds[4]==4096&&mos_admission_capacity_for(prepared)==2);
    assert(!mos_stop_for(prepared));
    assert(mos_instance_image_key(prepared)==9&&!strcmp(mos_instance_model_name(prepared),"CPU-adopted-input"));
    assert(mos_instance_is_native(prepared));
    assert(!mos_instance_destroy(prepared));
    assert(!mos_instance_is_native(prepared));
    for(unsigned i=0;i<ARRAY_SIZE(context_objects);i++)assert(!context_objects[i].data);
    puts("KERNEL_REGISTRY_HOST_PASS actual Rust/C multi-Instance API, scoped handles, default compatibility, retirement and no ID reuse; no GPU arithmetic");
}
#endif
static void image_formats_are_independent_of_catalogue_keys(void) {
 struct source_image image=native_fixture_image;image.key=2;
 struct engine_instance native={.format=MOS_IMAGE_NATIVE,.image_key=2};
 native.model.input=&image;native.model.live=true;
 u64 labels[11];assert(!mos_engine_instance_identity(&native,labels));
 assert(labels[0]==2&&labels[4]==1);
 struct engine_instance graph={.format=MOS_IMAGE_GRAPH,.image_key=77,.load_phase=4};
 graph.description=(struct mos_model_description){"borrowed-directory",1024,2048,77};
 assert(!mos_engine_instance_identity(&graph,labels));
 assert(labels[0]==77&&labels[4]==2);
}
static void captured_context_handback(void) {
    context_epoch=0;resume_calls=resume_error=0;
    struct engine_instance *a=calloc(1,sizeof(*a)),*b=calloc(1,sizeof(*b));
    struct source_instance *native=calloc(1,sizeof(*native));assert(a&&b&&native);a->format=b->format=MOS_IMAGE_NATIVE;
    a->last_captured=b->last_captured=true;
    assert(!engine_restore_captured(a)&&!resume_calls);
    struct mos_native_aliases aliases;
    assert(!m3_native_channel_acquire(&aliases,&native->lease));
    assert(!m3_native_channel_release(native->lease,0)&&context_epoch==1);
    assert(!engine_restore_captured(a)&&resume_calls==1&&a->captured_epoch==1);
    assert(!engine_restore_captured(a)&&resume_calls==1);
    /* A second Instance has its own cached provenance, despite its identical
     * last_captured flag. Neither borrows the other's successful restore. */
    assert(!engine_restore_captured(b)&&resume_calls==2&&b->captured_epoch==1);
    assert(!m3_native_channel_acquire(&aliases,&native->lease));
    assert(!m3_native_channel_release(native->lease,0)&&context_epoch==2);
    resume_error=-5;assert(engine_restore_captured(a)==-5&&a->captured_epoch==1);
    resume_error=0;assert(!engine_restore_captured(a)&&a->captured_epoch==2&&resume_calls==4);
    context_epoch=~0ULL;unsigned before=resume_calls;
    assert(!engine_restore_captured(a)&&!engine_restore_captured(a)&&resume_calls==before+2);
    free(native);free(a);free(b);context_epoch=0;resume_calls=resume_error=0;
}
/* Actual Flash owner adapter with controlled model-span fences. No device
 * arithmetic is substituted; this tests Request and span lifetimes only. */
struct flash_span_fixture {const int *tokens;u32 rows,position,posts;bool pending,complete,state_pending;u32 seen_rows[8],seen_pos[8];int output[8];};
static struct flash_span_fixture flash_span;
u32 mos_strata_model_capacity(void *p){assert(p==&flash_span);return ARRAY_SIZE(flash_span.output);}
int mos_strata_model_state_post(void *p){assert(p==&flash_span&&!flash_span.pending);flash_span.state_pending=true;return 0;}
int mos_strata_model_state_poll(void *p){assert(p==&flash_span&&flash_span.state_pending);flash_span.state_pending=false;return 1;}
int mos_strata_model_post(void *p,u32 phase,const int *tokens,u32 rows,u32 position,struct mos_speculation *verify) {
 assert(phase==(position>=10));
 assert(p==&flash_span&&!flash_span.pending&&!verify&&rows&&rows<=ARRAY_SIZE(flash_span.output));
 flash_span.tokens=tokens;flash_span.rows=rows;flash_span.position=position;
 if(flash_span.posts<ARRAY_SIZE(flash_span.seen_rows)){flash_span.seen_rows[flash_span.posts]=rows;flash_span.seen_pos[flash_span.posts]=position;}
 flash_span.pending=true;flash_span.complete=false;flash_span.posts++;return 0;
}
int mos_strata_model_poll(void *p,const int **out,u32 *rows) {
 assert(p==&flash_span&&flash_span.pending);
 if(!flash_span.complete)return 0;
 for(u32 i=0;i<flash_span.rows;i++)flash_span.output[i]=1000+flash_span.position+i;
 *out=flash_span.output;*rows=flash_span.rows;flash_span.pending=false;return 1;
}
/* Actual engine activation and park/wake order, with explicit host fences.
 * The Expert disk must stay unopened until original Programs have loaded. */
static struct {bool active,raw,programs,ready,bound;} activation_order;
static int activation_prepare_error;static unsigned activation_image_polls;
static const char activation_raw[]="borrowed Flash directory";
int mos_strata_image_post(void **out) {
 assert(out&&!*out&&!activation_order.active);
 memset(&activation_order,0,sizeof(activation_order));activation_order.active=true;
 *out=&activation_order;return 0;
}
int mos_strata_image_poll(void *image) {
 assert(image==&activation_order&&activation_order.active);activation_image_polls++;
 if(!activation_order.raw){activation_order.raw=true;return 0;}
 assert(activation_order.programs);activation_order.ready=true;return 1;
}
int mos_strata_image_view(void *image,struct mos_data_image **data,const void **raw,u64 *bytes) {
 assert(image==&activation_order);
 if(!activation_order.raw)return -EBUSY;
 *data=activation_order.ready?(struct mos_data_image *)&activation_order:NULL;
 *raw=activation_raw;*bytes=sizeof(activation_raw);return 0;
}
int mos_strata_model_create(void **out,const void *raw,u64 bytes) {
 assert(out&&!*out&&raw==activation_raw&&bytes==sizeof(activation_raw));
 assert(activation_order.raw&&!activation_order.ready&&!activation_order.programs);
 memset(&flash_span,0,sizeof(flash_span));*out=&flash_span;return 0;
}
int mos_strata_model_prepare_poll(void *model) {
 assert(model==&flash_span&&activation_order.raw&&!activation_order.ready);
 if(activation_prepare_error)return activation_prepare_error;
 activation_order.programs=true;return 1;
}
int mos_strata_model_bind(void *model,struct mos_data_image *data,const void *raw,u64 bytes) {
 assert(model==&flash_span&&data==(void *)&activation_order&&activation_order.ready&&activation_order.programs);
 assert(raw==activation_raw&&bytes==sizeof(activation_raw));activation_order.bound=true;return 0;
}
int mos_strata_model_bind_poll(void *model) {assert(model==&flash_span&&activation_order.bound);return 1;}
int mos_strata_model_describe(void *model,struct mos_model_description *out) {
 assert(model==&flash_span&&activation_order.bound);
 *out=(struct mos_model_description){"host-Flash-directory",1024,2048,2};return 0;
}
int mos_strata_model_close_poll(void *model) {
 assert(model==&flash_span&&!flash_span.pending&&!flash_span.state_pending);
 activation_order.programs=false;return 1;
}
int mos_strata_image_retire(void *image) {
 assert(image==&activation_order&&!activation_order.programs);
 memset(&activation_order,0,sizeof(activation_order));return 1;
}
static void flash_activation_order(void) {
 struct engine_instance c={.image_key=2,.format=MOS_IMAGE_GRAPH,.load_phase=1,.cur=-1};
 assert(!mos_strata_image_post(&c.flash_image));int rc;u32 polls=0;
 while((rc=mos_engine_image_poll(&c))==0)assert(++polls<16);
 assert(rc==1&&c.load_phase==4&&c.description.context==1024);
 assert(!strcmp(c.description.name,"host-Flash-directory"));
 assert(!mos_engine_instance_placement_post(&c,0,99));
 while((rc=mos_engine_instance_placement_poll(&c,99))==0)assert(++polls<32);
 assert(rc==1&&c.load_phase==5&&!c.flash&&!c.flash_image&&!mos_engine_instance_name(&c));
 assert(!mos_engine_instance_placement_post(&c,1,100));
 while((rc=mos_engine_instance_placement_poll(&c,100))==0)assert(++polls<48);
 assert(rc==1&&c.load_phase==4&&c.flash&&c.flash_image&&mos_engine_instance_name(&c));
 assert(!mos_engine_instance_placement_post(&c,0,101));
 while((rc=mos_engine_instance_placement_poll(&c,101))==0)assert(++polls<64);
 assert(rc==1&&!activation_order.active);
 /* Accepted Program owner and raw source remain reachable after failure. */
 c=(struct engine_instance){.image_key=2,.format=MOS_IMAGE_GRAPH,.load_phase=1,.cur=-1};polls=0;
 assert(!mos_strata_image_post(&c.flash_image));activation_prepare_error=-EIO;
 while((rc=mos_engine_image_poll(&c))==0)assert(++polls<16);
 assert(rc==-EIO&&c.load_error==-EIO&&c.flash==&flash_span&&c.flash_image==&activation_order);
 unsigned before=activation_image_polls;
 assert(mos_engine_image_poll(&c)==-EIO&&activation_image_polls==before&&activation_order.active);
 activation_prepare_error=0;
 assert(mos_strata_model_close_poll(c.flash)==1&&mos_strata_image_retire(c.flash_image)==1);
 puts("FLASH_ACTIVATION_ORDER_HOST_PASS directory_then_programs_then_tensors=1 park_wake_same_path=1 failed_owner_retained=1 no_gpu_math=1");
}
static void flash_prompt_spans(void) {
 /* cur=-1: the prompt Step loads the reserved request and drives the whole
  * prompt to its first token inside one Step. A prompt of at most
  * FLASH_SHORT_READ tokens takes the window path: the driver posts its own
  * chunks (here the 8-row capacity, then the last token's row), and the
  * owner's quantum is the whole prompt so the Step ends at its first token. */
 struct engine_instance c={.image_key=2,.format=MOS_IMAGE_GRAPH,.load_phase=4,.flash=&flash_span,.cur=-1,
  .description={.context=1024,.vocab=2048}};
 u32 prompt[10];for(u32 i=0;i<10;i++)prompt[i]=20+i;
 struct mos_work w={.handle={.slot=0,.generation=1},.request=99,.count=10};
 assert(!mos_engine_instance_reserve_budget(&c,&w,prompt,3));
 assert(c.flash_prompt_count==10);
 w.position=0;
 assert(mos_engine_instance_prefill_quantum(&c,512,1,&w)==10);  /* the whole prompt: the Step ends at its first token */
 assert(!mos_engine_instance_submit(&c,0,1,&w));
 /* Release is refused while the Step owns the request. */
 assert(mos_engine_instance_release(&c,&w)==-EBUSY);
 u32 out=0;int rc,polls=0;
 /* Drive the Step: window 1 (8 rows at 0), then the last token (1 row at 8). */
 while((rc=mos_engine_instance_poll(&c,&out))==0&&polls++<32) {
  if(flash_span.pending) {
   if(flash_span.position==0) {
    assert(flash_span.rows==8&&flash_span.position==0);
    for(u32 i=0;i<8;i++)assert(flash_span.tokens[i]==(int)prompt[i]);
   } else if(flash_span.posts==2) {
    /* the last prompt token's row: its sample is the first generated token */
    assert(flash_span.rows==1&&flash_span.position==8);
    assert(*flash_span.tokens==(int)prompt[8]);
   } else {
    /* the first decode window at position 9, after the Step returned */
   }
   flash_span.complete=true;
  }
 }
 assert(rc==1&&polls<32);
 /* The driver ran the span, the last prompt token, and the decode window
  * that follows it, all inside the one Step. */
 assert(flash_span.posts==3);
 assert(flash_span.seen_rows[0]==8&&flash_span.seen_pos[0]==0);
 assert(flash_span.seen_rows[1]==1&&flash_span.seen_pos[1]==8);
 assert(flash_span.seen_rows[2]==1&&flash_span.seen_pos[2]==9);
 assert(c.flash_position==10);
 assert(!mos_engine_instance_release(&c,&w));
 for(unsigned i=0;i<ARRAY_SIZE(context_objects);i++)assert(!context_objects[i].data);
 puts("FLASH_SPAN_OWNER_HOST_PASS prompt_span=8+1 posts=3 borrowed_inputs_and_output_fences=1 next_position=10 no_gpu_math=1");
}
static void flash_restored_prompt_suffix(void) {
 memset(&flash_span,0,sizeof(flash_span));
 struct engine_instance c={.image_key=2,.format=MOS_IMAGE_GRAPH,.load_phase=4,.flash=&flash_span,.cur=-1,
  .description={.context=1024,.vocab=2048}};
 u32 prompt[10];for(u32 i=0;i<10;i++)prompt[i]=20+i;
 struct mos_work w={.handle={.slot=0,.generation=9},.request=100,.count=10};
 assert(!mos_engine_instance_reserve_budget(&c,&w,prompt,3));
 /* Receipt already followed all readback/payload/Commit fences. The actual
  * owner must accept its nonzero position and preserve that destination. */
 c.reqs[c.cur].restored=9;c.flash_position=9;c.flash_new=false;w.position=9;
 assert(mos_engine_instance_prefill_quantum(&c,512,1,&w)==1);
 assert(!mos_engine_instance_submit(&c,0,1,&w));
 u32 out=0;int rc=0,polls=0;
 while((rc=mos_engine_instance_poll(&c,&out))==0&&polls++<24) {
  assert(!flash_span.state_pending); /* no initialized-version restore */
  if(flash_span.pending) {
   assert(flash_span.rows==1&&flash_span.position==9&&*flash_span.tokens==(int)prompt[9]);
   flash_span.complete=true;
  }
 }
 assert(rc==1&&polls<24&&flash_span.posts==1&&out==1009&&c.flash_position==10);
 assert(!mos_engine_instance_release(&c,&w));
 for(unsigned i=0;i<ARRAY_SIZE(context_objects);i++)assert(!context_objects[i].data);
 puts("FLASH_PREFIX_OWNER_HOST_PASS restored_position=9 suffix_rows=1 initialized_restore=0 no_gpu_math=1");
}
static void captured_request_rows(void) {
    struct engine_instance *c=calloc(1,sizeof(*c));assert(c);c->format=MOS_IMAGE_NATIVE;
    struct mos_work work[64],mapped[64];
    /* Rust can reuse any scheduler slot after earlier requests retire. */
    for(u32 i=0;i<ARRAY_SIZE(work);i++) {
        u32 owner=MOS_REQUEST_CAPACITY-1-i;
        u32 row=engine_captured_free_row(c,ARRAY_SIZE(work));assert(row==i+1);
        c->captured_rows[owner]=row;
        work[i]=(struct mos_work){.handle={.slot=owner,.generation=i+2},.request=i+11,.position=7,.token=21,.count=128};
    }
    assert(!engine_captured_free_row(c,ARRAY_SIZE(work)));
    assert(engine_captured_work(c,ARRAY_SIZE(work),work,mapped));
    for(u32 i=0;i<ARRAY_SIZE(work);i++) {
        assert(mapped[i].handle.slot==i && mapped[i].handle.generation==work[i].handle.generation);
        assert(mapped[i].request==work[i].request && mapped[i].position==7 && mapped[i].token==21 && mapped[i].count==128);
    }
    c->captured_rows[work[9].handle.slot]=0;
    assert(!engine_captured_work(c,ARRAY_SIZE(work),work,mapped));
    assert(engine_captured_free_row(c,ARRAY_SIZE(work))==10);
    assert(!engine_captured_work(c,MOS_REQUEST_CAPACITY+1,work,mapped));
    free(c);
}
static void native_only_admissions(void) {
    struct engine_instance *c=calloc(1,sizeof(*c));assert(c);c->format=MOS_IMAGE_NATIVE;
    struct source_image image=native_fixture_image;image.captured_kv=true;
    c->model.input=&image;c->model.live=true;fixture_pool_init(&c->model);
    u32 prompt[2048]={0};
    struct mos_work w={.handle={.slot=SOURCE_REQUESTS-1},.request=1,.count=128};
    unsigned before=captured_reserves;
    assert(!reserve_both(c,&w,prompt,128) && c->captured_rows[w.handle.slot]==1);
    assert(captured_reserves==before+1 && captured_binds);
    struct mos_work mapped=w;mapped.handle.slot=0;
    assert(!source_release(&c->model,&w) && !mos_gpu_release(&mapped));c->captured_rows[w.handle.slot]=0;
    w.request++;w.count=2048;
    assert(!reserve_both(c,&w,prompt,128) && !c->captured_rows[w.handle.slot]);
    assert(captured_reserves==before+1 && c->model.credits[w.handle.slot]==2175);
    assert(!source_release(&c->model,&w));
    w.request++;w.count=1024;captured_slot_limit=1024;
    assert(!reserve_both(c,&w,prompt,128) && !c->captured_rows[w.handle.slot]);
    assert(captured_reserves==before+1);assert(!source_release(&c->model,&w));captured_slot_limit=1152;
    w.request++;w.count=128;w.position=64;
    assert(!reserve_both(c,&w,prompt,128) && !c->captured_rows[w.handle.slot]);
    assert(captured_reserves==before+1 && c->model.reserved_slots);
    assert(!source_release(&c->model,&w) && !c->model.reserved_slots);
    free(c);puts("NATIVE_ADMISSION_HOST_PASS long_and_context_miss_keeps_native=1 restored_prefix_native_only=1 no_gpu_math=1");
}
static void long_request_pool(void) {
    struct source_instance *model=calloc(1,sizeof(*model));assert(model);model->live=true;fixture_pool_init(model);
    u32 *prompt=calloc(SOURCE_SEQUENCE,sizeof(*prompt));assert(prompt);
    struct mos_work w={.handle={.slot=MOS_REQUEST_CAPACITY-1},.request=42};
    const u32 counts[]={2048,SOURCE_SEQUENCE-128,SOURCE_SEQUENCE-594,1};
    const u32 budgets[]={128,128,594,SOURCE_SEQUENCE-1};
    for(unsigned n=0;n<ARRAY_SIZE(counts);n++) {
        w.count=counts[n];u32 budget=budgets[n];
        u32 need=w.count+budget-1;
        struct mos_submission item={.count=w.count,.budget=budget};
        assert(!source_admit_check(model,1,&item));
        assert(!source_reserve_budget(model,&w,prompt,budget));
        assert(model->credits[w.handle.slot]==need && model->request_data[w.handle.slot].bytes==(w.count+need)*sizeof(u32));
        for(u32 i=0;i<need;i++)assert(model->slot[w.handle.slot][i] && model->kv_blocks[1+(model->slot[w.handle.slot][i]-1)/SOURCE_KV_BLOCK_TOKENS].refs);
        model->step_queued=true;model->count=1;model->work[0]=w;
        assert(source_release(model,&w)==-EBUSY && model->request_data[w.handle.slot].allocated);
        model->step_queued=false;assert(!source_release(model,&w) && !model->reserved_slots);
    }
    w.count=SOURCE_SEQUENCE-1;
    assert(source_reserve_budget(model,&w,prompt,128)==-EINVAL);
    assert(!model->request_data[w.handle.slot].allocated);
    printf("LONG_KV_ADMISSION_HOST_PASS context=%u physical_pool_slots=%u grid_expansion=0 no_gpu_math=1\n",SOURCE_SEQUENCE,source_kv_slots(model));
    free(prompt);free(model->forward.layers);free(model);
}
static void request_metadata_free_failure(void) {
    struct source_instance *model=calloc(1,sizeof(*model));assert(model);model->live=true;fixture_pool_init(model);
    u32 prompt[3]={10,20,30};
    struct mos_work a={.handle={.slot=0},.request=71,.count=3},b={.handle={.slot=1},.request=72,.count=3};
    assert(!source_reserve_budget(model,&a,prompt,2));u32 first=model->slot[0][0];
    reject_registry_free=2;
    assert(source_release(model,&a)==-EIO);
    assert(model->owners[0]==71 && !model->credits[0] && !model->reserved_slots && model->request_data[0].allocated);
    assert(!source_reserve_budget(model,&b,prompt,2) && model->slot[1][0]==first);
    reject_registry_free=0;assert(!source_release(model,&a));
    assert(model->kv_blocks[1+(first-1)/SOURCE_KV_BLOCK_TOKENS].refs && model->credits[1]==4 && model->reserved_slots==source_kv_charge(4));
    assert(!source_release(model,&b) && !model->reserved_slots);
    assert(!model->request_data[0].allocated && !model->request_data[1].allocated);
    free(model->forward.layers);free(model);
}
static void request_index_metadata_extent(void) {
    struct source_instance *model=calloc(1,sizeof(*model));assert(model);
    u64 end=initialize_test_instance(model,0x6500000000);
    struct mos_native_forward *f=&model->forward;
    assert(f->indices+SOURCE_INDEX_CAPACITY*8<=f->splits);
    assert(end<=model->metadata.va+model->metadata.bytes);
    u64 *indices=source_meta_cpu(model,f->indices),*qo=source_meta_cpu(model,f->qo);
    u32 *splits=source_meta_cpu(model,f->splits);
    indices[SOURCE_INDEX_CAPACITY-1]=37;splits[0]=91;qo[SOURCE_REQUESTS]=SOURCE_ROWS;
    memset(source_meta_cpu(model,f->counter_zero),0,4096);
    assert(indices[SOURCE_INDEX_CAPACITY-1]==37 && splits[0]==91 && qo[SOURCE_REQUESTS]==SOURCE_ROWS);
    printf("REQUEST_INDEX_METADATA_HOST_PASS indices=%llu requested_bytes=%llu prior_row_grid_bytes=%llu no_gpu_math=1\n",
        (unsigned long long)SOURCE_INDEX_CAPACITY,(unsigned long long)SOURCE_METADATA_BYTES,
        (unsigned long long)SOURCE_ROWS*(SOURCE_SEQUENCE*8ULL+128)+65536);
    free(role_va(model->scratch.physical));free(role_va(model->metadata.physical));
    free(role_va(model->frames.physical));free(role_va(model->frame_input.physical));free(model->forward.layers);free(model);
}
static void prefix_block_lifetimes(void) {
    struct source_instance *model=calloc(1,sizeof(*model));assert(model);
    initialize_test_instance(model,0x6500000000);
    struct mos_work cache={.handle={.slot=SOURCE_REQUESTS},.request=~0U,.count=17};
    assert(!source_prefix(model,0,&cache));
    assert(!model->credits[cache.handle.slot] && !model->reserved_slots);
    u32 prompt[33]={0};
    struct mos_work a={.handle={.slot=0},.request=21,.count=33};
    struct mos_work b={.handle={.slot=1},.request=22,.count=33,.position=17};
    struct mos_work c={.handle={.slot=2},.request=23,.count=33};
    assert(!source_reserve_budget(model,&a,prompt,1));
    model->positions[0]=33;model->step_queued=true;
    assert(source_prefix(model,1,&a)==-EBUSY);model->step_queued=false;
    assert(!source_prefix(model,1,&a));
    u32 block=1+(model->slot[0][0]-1)/SOURCE_KV_BLOCK_TOKENS;
    assert(model->kv_blocks[block].refs==2);
    assert(!source_reserve_budget(model,&b,prompt,1));
    u32 private_tail=model->slot[1][16];
    const u32 mock_slots=128;
    model->kv=(struct source_object){.mapped=true,.tier=1,.va=0x7500000000,
        .bytes=(u64)model->forward.layer_count*2*mock_slots*(native_fixture_layout.cell_bytes)};
    model->kv.physical=(uintptr_t)calloc(1,model->kv.bytes);assert(model->kv.physical);
    for(u32 i=0;i<model->forward.layer_count;i++) {
        struct mos_native_layer *l=&model->forward.layers[i];
        l->k=model->kv.va+(u64)i*2*mock_slots*(native_fixture_layout.cell_bytes);
        l->v=l->k+(u64)mock_slots*(native_fixture_layout.cell_bytes);
        memset((u8 *)role_va(model->kv.physical)+l->k-model->kv.va+(u64)model->slot[0][16]*(native_fixture_layout.cell_bytes),i+1,(native_fixture_layout.cell_bytes));
        memset((u8 *)role_va(model->kv.physical)+l->v-model->kv.va+(u64)model->slot[0][16]*(native_fixture_layout.cell_bytes),i+65,(native_fixture_layout.cell_bytes));
    }
    completion=1;copy_count=0;unsigned before=posts;
    assert(!source_prefix(model,2,&b) && posts-before==2*model->forward.layer_count);
    assert(model->positions[1]==17 && model->slot[1][0]==model->slot[0][0]);
    assert(model->slot[1][16]==private_tail && private_tail!=model->slot[0][16]);
    for(u32 i=0;i<model->forward.layer_count;i++) {
        struct mos_native_layer *l=&model->forward.layers[i];
        assert(*((u8 *)role_va(model->kv.physical)+l->k-model->kv.va+(u64)private_tail*(native_fixture_layout.cell_bytes))==i+1);
        assert(*((u8 *)role_va(model->kv.physical)+l->v-model->kv.va+(u64)private_tail*(native_fixture_layout.cell_bytes))==i+65);
    }
    assert(model->kv_blocks[block].refs==3);
    assert(!source_release(model,&a) && model->kv_blocks[block].refs==2);
    assert(!source_reserve_budget(model,&c,prompt,1));model->positions[2]=33;
    assert(!source_prefix(model,1,&c) && model->kv_blocks[block].refs==1);
    assert(!source_prefix(model,3,&cache) && !model->prefix_owner);
    assert(model->kv_blocks[block].refs==1); /* Old reader survives replacement and cache release. */
    assert(!source_release(model,&b) && !source_release(model,&c) && !model->reserved_slots);
    assert(model->free_blocks==(source_kv_slots(model)-1)/SOURCE_KV_BLOCK_TOKENS);
    free(role_va(model->kv.physical));free(role_va(model->scratch.physical));free(role_va(model->metadata.physical));
    free(role_va(model->frames.physical));free(role_va(model->frame_input.physical));free(model->forward.layers);free(model);
    channel_model=NULL;completion=posts=0;
    printf("PREFIX_BLOCK_HOST_PASS immutable_alias=1 private_partial_tail=1 replacement_keeps_readers=1 no_gpu_math=1\n");
}
static void prefix_aligned_blocks(void) {
    struct engine_instance *engine=calloc(1,sizeof(*engine));assert(engine);engine->format=MOS_IMAGE_NATIVE;
    struct source_instance *model=&engine->model;
    model->live=true;fixture_pool_init(model);
    struct mos_work cache={.handle={.slot=SOURCE_REQUESTS},.request=~0U,.count=1024};
    assert(!engine_prefix(engine,0,&cache));
    /* The real last Request and dedicated cache owner coexist. */
    u32 one=1;
    struct mos_work last={.handle={.slot=SOURCE_REQUESTS-1},.request=33,.count=1};
    assert(!source_reserve_budget(model,&last,&one,1));
    assert(model->owners[SOURCE_REQUESTS]==~0U && model->owners[SOURCE_REQUESTS-1]==33);
    assert(source_reserve_budget(model,&cache,&one,1)==-EINVAL);
    assert(engine_prefix(engine,1,&cache)==-EINVAL);
    assert(!source_release(model,&last));
    u32 prompt[1152]={0};
    struct mos_work a={.handle={.slot=0},.request=11,.count=1152};
    struct mos_work b={.handle={.slot=1},.request=12,.count=1152,.position=1024};
    assert(!source_reserve_budget(model,&a,prompt,1));model->positions[0]=1152;
    assert(!engine_prefix(engine,1,&a));
    assert(!source_reserve_budget(model,&b,prompt,1));unsigned before=posts;
    engine->captured_rows[1]=4;unsigned released=captured_releases;
    assert(!engine_prefix(engine,2,&b) && posts==before && model->positions[1]==1024);
    assert(!engine->captured_rows[1] && captured_releases==released+1);
    for(u32 p=0;p<1024;p++)assert(model->slot[0][p]==model->slot[1][p]);
    for(u32 p=1024;p<1152;p++)assert(model->slot[0][p]!=model->slot[1][p]);
    assert(model->reserved_slots==1152+128); /* One shared immutable1024-token prefix. */
    assert(!source_release(model,&a) && model->reserved_slots==1152);
    assert(!source_release(model,&b) && model->reserved_slots==1024);
    model->retained=true;
    assert(!engine_prefix(engine,3,&cache) && !model->reserved_slots);
    for(u32 p=0;p<SOURCE_OWNERS;p++)assert(!model->request_data[p].allocated);
    printf("PREFIX1024_HOST_PASS shared_tokens=1024 private_suffix=128 copies=0 no_gpu_math=1\n");
    free(engine);
}
static void provider_prefix_keys(void) {
    struct source_instance *model=calloc(1,sizeof(*model));assert(model);
    model->live=true;fixture_pool_init(model);
    const u32 kept=2048,count=2176;
    struct mos_work cache={.handle={.slot=SOURCE_REQUESTS},.request=~0U,.count=kept};
    assert(!source_prefix(model,0,&cache));
    assert(model->request_data[SOURCE_REQUESTS].bytes==2ULL*kept*sizeof(u32));
    u32 *prompt=calloc(count,sizeof(u32));assert(prompt);prompt[kept-1]=9;
    struct mos_work work={.handle={.slot=0},.request=11,.count=count};
    assert(!source_reserve_budget(model,&work,prompt,1));model->positions[0]=count;
    assert(!source_prefix(model,1,&work)&&!source_prefix_publish_key(model,&work,17));
    assert(model->prompt[SOURCE_REQUESTS]!=model->prompt[0]);
    memset(prompt,1,count*sizeof(u32)); /* Caller input can disappear after Reserve. */
    assert(!source_prefix_match(model,prompt,count,17));
    assert(source_prefix_match(model,model->prompt[0],count,17)==kept);
    assert(!source_prefix_match(model,model->prompt[0],count,18));
    assert(!source_prefix_match(model,model->prompt[0],kept,17));
    memcpy(prompt,model->prompt[0],count*sizeof(u32));prompt[kept-1]^=1;
    assert(!source_prefix_match(model,prompt,count,17));prompt[kept-1]^=1;
    assert(source_prefix_match(model,prompt,count,17)==kept);
    u32 block=1+(model->slot[0][0]-1)/SOURCE_KV_BLOCK_TOKENS,refs=model->kv_blocks[block].refs;
    source_prefix_invalidate(model);
    assert(!source_prefix_match(model,prompt,count,17)&&model->kv_blocks[block].refs==refs);
    assert(!source_prefix_publish_key(model,&work,18)&&source_prefix_match(model,prompt,count,18)==kept);
    assert(!source_release(model,&work)&&!source_prefix(model,3,&cache)&&!model->prefix_scope);
    assert(!source_prefix_match(model,prompt,count,18));free(prompt);free(model);
    puts("PREFIX_KEY_HOST_PASS tokens=2048 exact_scopes=1 owned_input=1 metadata_only_flush=1 single_memory_index=1 no_gpu_math=1");
}
static void fragmented_request_blocks(void) {
    struct source_instance *model=calloc(1,sizeof(*model));assert(model);
    model->live=true;fixture_pool_init(model);u32 initial=model->free_blocks;
    u32 prompt[49]={0};struct mos_work w[4];
    for(u32 i=0;i<4;i++)w[i]=(struct mos_work){.handle={.slot=i},.request=100+i,.count=i==3?49:17};
    for(u32 i=0;i<3;i++)assert(!source_reserve_budget(model,w+i,prompt,1));
    assert(model->free_blocks==initial-6);
    u32 gap=model->slot[1][0];assert(!source_release(model,w+1));
    assert(!source_reserve_budget(model,w+3,prompt,1));
    assert(model->slot[3][0]==gap);
    assert(model->slot[3][32]!=model->slot[3][31]+1); /* Reuse the hole, then a distinct free run. */
    bool *seen=calloc(source_kv_slots(model),1);assert(seen);
    for(u32 i=0;i<4;i++)if(i!=1)
        for(u32 p=0;p<model->credits[i];p++){u32 cell=model->slot[i][p];assert(!seen[cell]);seen[cell]=true;}
    for(u32 i=0;i<4;i++)if(i!=1)assert(!source_release(model,w+i));
    assert(model->free_blocks==initial && !model->reserved_slots);
    printf("BLOCK_KV_HOST_PASS block_tokens=%u fragmented_admission=1 fenced_reuse=1 no_gpu_math=1\n",SOURCE_KV_BLOCK_TOKENS);
    free(seen);free(model->forward.layers);free(model);
}
static void request_capacity_pool(void) {
    struct source_instance *model=calloc(1,sizeof(*model));assert(model);model->live=true;fixture_pool_init(model);
    u32 prompt[128]={0};struct mos_work work[MOS_REQUEST_CAPACITY];
    bool *seen=calloc(source_kv_slots(model),sizeof(*seen));assert(seen);
    for(u32 owner=0;owner<MOS_REQUEST_CAPACITY;owner++) {
        work[owner]=(struct mos_work){.handle={.slot=owner},.request=owner+1,.count=128};
        assert(source_reserve_budget(model,work+owner,prompt,128)==0);
        assert(model->request_data[owner].allocated && model->request_data[owner].bytes==(128+255)*sizeof(u32));
        assert(model->prompt[owner]==model->slot[owner]+255);
        for(u32 p=0;p<255;p++){u32 slot=model->slot[owner][p];assert(slot && slot<source_kv_slots(model) && !seen[slot]);seen[slot]=true;}
    }
    assert(model->reserved_slots==MOS_REQUEST_CAPACITY*source_kv_charge(255));
    for(u32 owner=0;owner+1<MOS_REQUEST_CAPACITY;owner++)assert(source_release(model,work+owner)==0);
    assert(source_unload(model)==-EBUSY);
    assert(source_placement_post(model,0,1)==-EBUSY);
    assert(source_release(model,work+MOS_REQUEST_CAPACITY-1)==0);
    assert(!model->reserved_slots);
    for(u32 owner=0;owner<MOS_REQUEST_CAPACITY;owner++)
        assert(!model->request_data[owner].allocated && !model->prompt[owner] && !model->slot[owner]);
    for(u32 block=1;block<ARRAY_SIZE(model->kv_blocks);block++)assert(!model->kv_blocks[block].refs);
    assert(model->free_blocks==(source_kv_slots(model)-1)/SOURCE_KV_BLOCK_TOKENS);
    printf("REQUEST_METADATA_HOST_PASS requests=%u owned_live_bytes=%zu fixed_grid_bytes_at_context_limit=%zu release_fenced=1 no_gpu_math=1\n",MOS_REQUEST_CAPACITY,(size_t)MOS_REQUEST_CAPACITY*(128+255)*sizeof(u32),(size_t)MOS_REQUEST_CAPACITY*(1024+SOURCE_SEQUENCE)*sizeof(u32));
    assert(SOURCE_SCRATCH_BYTES>512ULL<<20);
    free(seen);free(model->forward.layers);free(model);
}
/* An uncertain mapping can precede move_stage; neither retry nor teardown
 * may reclaim its Move or independent CE, even without a compute lease. */
static void uncertain_move_lifetime(void) {
    struct source_instance *model=calloc(1,sizeof(*model));assert(model);
    model->move_op.active=1;
    assert(source_move_next(model)==-EBUSY);
    assert(source_drop_channel(model)==-EBUSY);
    assert(source_unload(model)==-EBUSY);
    model->move_op.active=0;model->ce_move.lease=99;
    assert(source_move_next(model)==-EBUSY);
    assert(source_drop_channel(model)==-EBUSY);
    assert(source_unload(model)==-EBUSY);
    free(model);
}
int main(void) {
    assert(!source_layout_derive(&native_fixture_image,&native_fixture_layout));
    uncertain_move_lifetime();
    captured_request_rows();
    request_capacity_pool();
    long_request_pool();
    native_only_admissions();
    request_metadata_free_failure();
    fragmented_request_blocks();
    prefix_block_lifetimes();
    prefix_aligned_blocks();
    provider_prefix_keys();
    request_index_metadata_extent();
    image_formats_are_independent_of_catalogue_keys();
    captured_context_handback();
    /* A retained diagnostic skips forward on reload, but cannot leave the
     * fresh activation Tensor behind. Real mapped/MMU retirement is covered
     * by the unchanged full GPU lifecycle gate. This host case checks backing. */
    {
        static struct source_instance reloaded;
        const u32 ids[64]={0};struct source_image image=native_fixture_image;
        image.training_forward_ids=ids;reloaded.input=&image;
        struct mos_object_id id;
        assert(mos_role_ram_alloc(4,128,64,&id)==0);
        reloaded.training_tape.id=id;reloaded.training_tape.allocated=true;
        retained_training_receipt=true;
        assert(source_training_probe(&reloaded)==0);
        assert(!reloaded.training_tape.allocated && !context_objects[id.slot].data);
        /* Reload also retires all fresh loss auxiliary objects on the skip. */
        struct source_object *aux[]={&reloaded.training_gradient,&reloaded.training_loss_workspace,&reloaded.training_labels,&reloaded.training_hidden_gradient,&reloaded.training_norm_inputs,&reloaded.training_norm_gradient,&reloaded.training_down_gradient,&reloaded.training_silu_gradient,&reloaded.training_gate_up_gradient};
        struct mos_object_id backing[9];
        for(unsigned i=0;i<9;i++) {
            /* This structural fixture allocates only mock RAM Program backing;
             * real Gradient kind/mapping/fences belong to the full GPU gate. */
            assert(!mos_role_ram_alloc(4,128,64,&backing[i]));
            aux[i]->id=backing[i];aux[i]->allocated=true;
        }
        assert(!source_training_probe(&reloaded));
        for(unsigned i=0;i<9;i++)assert(!aux[i]->allocated && !context_objects[backing[i].slot].data);
        retained_training_receipt=false;memset(&reloaded,0,sizeof(reloaded));
    }

    training_private_capacity();
    /* A half-installed training Image must not start a GPU load. */
    struct mos_native_program_source lora_inputs[3]={
        {.role="embedding"},{.role="lora_add_q"},{.role="lora_add_v"}};
    struct source_image lora_image={.programs=lora_inputs,.program_count=1};
    assert(source_lora_programs(&lora_image)==0);
    lora_image.program_count=2;assert(source_lora_programs(&lora_image)==-EINVAL);
    lora_image.program_count=3;assert(source_lora_programs(&lora_image)==1);
    lora_inputs[0].role="lora_add_q";assert(source_lora_programs(&lora_image)==-EINVAL);
    assert(source_lora_programs(NULL)==-EINVAL);
    struct mos_native_program_source loss_inputs[]={ {.role="loss_partial"},{.role="loss_reduce"},
        {.role="loss_gradient"},{.role="lora_add_q"},{.role="lora_add_v"} };
    const u32 ids[64]={0};const u64 labels[64]={0};
    struct source_image loss_image={.programs=loss_inputs,.program_count=1,
        .training_forward_ids=ids,.training_forward_labels=labels};
    assert(source_loss_programs(&loss_image)==-EINVAL);
    loss_image.program_count=5;assert(source_loss_programs(&loss_image)==1);
    loss_inputs[1].role="loss_partial";assert(source_loss_programs(&loss_image)==-EINVAL);
    loss_inputs[1].role="loss_reduce";loss_image.training_forward_labels=NULL;
    assert(source_loss_programs(&loss_image)==-EINVAL);

#ifdef KERNEL_REGISTRY_TEST
    kernel_registry_states();return 0;
#endif

    engine_instance_states();
    flash_activation_order();
    flash_prompt_spans();
    flash_restored_prompt_suffix();
    instance_kv_bindings();
    parking_states(1);parking_states(4);
    instance_mapping_bounds();adjacent_compute_dependencies();prepared_compute_reuse();
    directory_lifetime();
    heterogeneous_layouts();
    instance_states();
    struct mos_native_forward *f=&source_model.forward;
    u64 cursor=initialize_test_instance(&source_model,0x4500000000);
    struct mos_native_model_op metadata={.kind=2,.destination=cursor,.copy_bytes=4,.parameters={0x12,0x34,0x56,0x78}};
    assert(source_emit(&source_model,&metadata)==0 && !memcmp(source_meta_cpu(&source_model,cursor),metadata.parameters,4));
    metadata.destination=source_model.metadata.va+source_model.metadata.bytes-2;
    assert(source_emit(&source_model,&metadata)==-EINVAL);
    metadata.destination=cursor;metadata.copy_bytes=sizeof(metadata.parameters)+1;
    assert(source_emit(&source_model,&metadata)==-EINVAL);
    metadata.copy_bytes=4;source_model.pending=true;
    assert(source_emit(&source_model,&metadata)==-EINVAL);source_model.pending=false;
    /* Uploaded frames must precede the original stream and be held behind
     * their own non-stale acquire. A host mock proves ownership/order only. */
    memset(source_frame(&source_model,0),0x5a,SOURCE_CONSTANT_BYTES);
    memset(source_frame_qmd(&source_model,0),0x6b,SOURCE_QMD_BYTES);
    struct mos_native_model_op final={.kind=1,.source=0x4200000000,.destination=0x4300000000,.copy_bytes=8};
    assert(source_take_channel(&source_model)==0 && source_emit(&source_model,&final)==0);
    source_model.frames_used=SOURCE_FRAMES+1;
    assert(source_upload_frames(&source_model)==-EINVAL && source_model.words==17);
    source_model.frames_used=1;assert(source_upload_frames(&source_model)==0);
    assert(source_model.words==40 && source_model.ops==2 && source_model.release==1);
    assert(source_commands(&source_model)[0]==2 && source_commands(&source_model)[17]==0x20050017 &&
           source_commands(&source_model)[18]==~0U && source_commands(&source_model)[23]==1);
    assert(copies[1].source==source_model.frame_input.va &&
           copies[1].destination==source_model.frames.va && copies[1].bytes==source_qmd_offset(&source_model,1));
    assert(source_post(&source_model)==0 && !source_model.frame_constants_ready);completion=1;assert(source_poll_stream(&source_model)==1);
    assert(!memcmp(role_va(source_model.frames.physical),source_frame(&source_model,0),source_qmd_offset(&source_model,1)));
    assert(source_model.frame_constants_ready && !source_model.frame_upload_pending);
    assert(source_reset_stream(&source_model)==0);
    source_model.compiled.valid=true; /* Identical prepared bindings. */
    memset(role_va(source_model.frames.physical+source_qmd_offset(&source_model,0)),0xa5,SOURCE_QMD_BYTES);
    memset(source_frame(&source_model,0),0x7c,SOURCE_CONSTANT_BYTES); /* Not uploaded on a hit. */
    assert(source_emit(&source_model,&final)==0);source_model.frames_used=1;
    assert(source_upload_frames(&source_model)==0 && copies[1].bytes==SOURCE_QMD_BYTES);
    assert(copies[1].source==source_model.frame_input.va+SOURCE_QMD_OFFSET &&
           copies[1].destination==source_model.frames.va+SOURCE_QMD_OFFSET);
    assert(source_post(&source_model)==0);assert(source_poll_stream(&source_model)==1);
    assert(*(u8 *)role_va(source_model.frames.physical)==0x5a);
    assert(!memcmp(role_va(source_model.frames.physical+source_qmd_offset(&source_model,0)),
                   source_frame_qmd(&source_model,0),SOURCE_QMD_BYTES));
    assert(source_drop_channel(&source_model)==0 && source_reset_stream(&source_model)==0);
    source_model.compiled.valid=false;
    posts=0;completion=0;copy_count=0;
    struct mos_work w={.handle={.slot=0},.request=1,.count=3};uint32_t prompt[]={10,20,30},out[1];
    assert(source_reserve_budget(&source_model,&w,prompt,128)==0);assert(source_reserve_budget(&source_model,&w,prompt,128)==-EINVAL);
    assert(source_model.reserved_slots==source_kv_charge(130));
    struct mos_submission batch[SOURCE_REQUESTS];
    for(unsigned i=0;i<SOURCE_REQUESTS;i++)batch[i]=(struct mos_submission){.count=512,.budget=1};
    assert(source_admit_check(&source_model,SOURCE_REQUESTS,batch)==0);
    /* Native storage now scales with Request capacity. Fill it through actual
     * reservations instead of assuming the retired fixed KV cell count. */
    uint32_t full_prompt[1024]={0};struct mos_work occupants[SOURCE_REQUESTS];
    for(unsigned i=1;i<SOURCE_REQUESTS;i++) {
        occupants[i]=(struct mos_work){.handle={.slot=i},.request=i+1,.count=1024};
        assert(!source_reserve_budget(&source_model,occupants+i,full_prompt,128));
    }
    for(unsigned i=0;i<SOURCE_REQUESTS;i++)batch[i]=(struct mos_submission){.count=128,.budget=128};
    assert(source_admit_check(&source_model,SOURCE_REQUESTS,batch)==-ENOSPC);
    for(unsigned i=1;i<SOURCE_REQUESTS;i++)assert(!source_release(&source_model,occupants+i));
    assert(source_model.reserved_slots==source_kv_charge(130));
    assert(source_prefill_quantum(&source_model,64,1,&w)==64);
    forward_error=-ENOSPC;
    assert(source_submit(&source_model,0,1,&w)==-ENOSPC && posts==0 && !source_model.pending);
    assert(source_model.positions[0]==0);
    forward_error=0;copy_count=0; /* Discard mock records from the unposted failed Step. */
    assert(source_submit(&source_model,0,1,&w)==0 && posts==1 && source_model.pending);
    assert(source_drop_channel(&source_model)==-EBUSY && channel_held);
    uint32_t *indptr=source_meta_cpu(&source_model,f->indptr);uint64_t *indices=source_meta_cpu(&source_model,f->indices);
    uint64_t *qo=source_meta_cpu(&source_model,f->qo);
    assert(f->phase==0 && f->max_extend==3 && qo[0]==0 && qo[1]==3);
    assert(indptr[0]==0 && indptr[1]==0); /* No retained prefix yet. */
    struct mos_work other={.handle={.slot=1},.request=9,.count=3};
    assert(source_reserve_budget(&source_model,&other,prompt,128)==0);
    assert(source_release(&source_model,&other)==0); /* Unrelated GPU work owns no slot here. */
    *(uint32_t *)source_meta_cpu(&source_model,f->counter_zero)=41;
    assert(source_release(&source_model,&w)==-EBUSY);assert(source_submit(&source_model,0,1,&w)==-EBUSY);
    assert(*(uint32_t *)source_meta_cpu(&source_model,f->counter_zero)==41);
    assert(source_poll(&source_model,out)==0 && source_model.positions[0]==0);
    completion=1;*(uint64_t *)source_meta_cpu(&source_model,f->tokens)=123;
    assert(source_poll(&source_model,out)==1 && out[0]==123 && source_model.positions[0]==3);
    assert(source_submit(&source_model,0,1,&w)==-EINVAL && posts==1);
    w.position=3;w.token=123;completion=0;source_model.profiling=true;
    assert(source_submit(&source_model,1,1,&w)==0 && posts==2 && source_model.pending);
    assert(f->phase==1 && f->rows==1 && f->outputs==1);
    assert(indptr[0]==0 && indptr[1]==4);
    for(unsigned i=0;i<4;i++)assert(indices[i]==source_model.slot[0][i]);
    /* Upload exactly the current causal index prefix, not reserved capacity.
     * Split outputs stay device-local and must not be overwritten by CPU. */
    assert(copies[0].source==f->indptr && copies[0].destination==source_model.attention_metadata && copies[0].bytes==8);
    assert(copies[1].source==f->indices && copies[1].destination==source_model.attention_metadata+SOURCE_ATTN_INDICES && copies[1].bytes==32);
    assert(source_model.indices_used==4);
    assert(copies[2].source==f->ids && copies[2].destination==source_model.attention_metadata+SOURCE_INPUT_IDS && copies[2].bytes==8);
    assert(copies[3].source==f->positions && copies[3].bytes==8);
    assert(copies[4].source==f->slots && copies[4].bytes==8);
    assert(copies[5].source==f->lengths && copies[5].bytes==4);
    assert(copies[6].source==f->qo && copies[6].bytes==16);
    assert(source_model.profile_step && source_submit(&source_model,1,1,&w)==-EBUSY && source_model.profile_step);
    completion=1;assert(source_poll(&source_model,out)==1 && source_model.positions[0]==4);
    const u8 *cached=role_va(source_model.scratch.physical);
    assert(*(const u64 *)(cached+SOURCE_INPUT_IDS)==123 && *(const u64 *)(cached+SOURCE_INPUT_POSITIONS)==3);
    assert(*(const u64 *)(cached+SOURCE_INPUT_SLOTS)==source_model.slot[0][3]);
    assert(*(const u32 *)(cached+SOURCE_INPUT_LENGTHS)==4);
    assert(!memcmp(cached+SOURCE_ATTN_INDICES,indices,4*8));
    /* A host mock cannot qualify device clocks; never report its zero clock
     * as valid GPU execution time. The accepted decode still retires once. */
    assert(source_model.times[MOS_PROFILE_STEPS]==1 && source_model.times[MOS_PROFILE_DEVICE_INTERVALS]==0 && source_model.times[MOS_PROFILE_INVALID_DEVICE_INTERVALS]==1);
    assert(source_model.times[MOS_PROFILE_METADATA_NS]>0 && source_model.times[MOS_PROFILE_COMPOSE_NS]>=source_model.times[MOS_PROFILE_EMIT_NS]);
    u64 native_counts[MOS_PROFILE_WORDS],captured_counts[MOS_PROFILE_WORDS];
    mos_profile_reset(native_counts,MOS_PROFILE_NATIVE_FIELDS);
    mos_profile_reset(captured_counts,MOS_PROFILE_CAPTURED_FIELDS);
    native_counts[MOS_PROFILE_STEPS]=1;captured_counts[MOS_PROFILE_STEPS]=2;
    native_counts[MOS_PROFILE_SUBMIT_NS]=3;captured_counts[MOS_PROFILE_SUBMIT_NS]=4;
    mos_profile_merge(native_counts,captured_counts);
    assert(native_counts[MOS_PROFILE_STEPS]==3 && native_counts[MOS_PROFILE_SUBMIT_NS]==7);
    assert(!(native_counts[MOS_PROFILE_AVAILABLE]&MOS_PROFILE_BIT(COMPOSE_NS)));
    source_model.profiling=false;
    assert(source_release(&source_model,&w)==0);
    assert(source_model.reserved_slots==0 && source_admit_check(&source_model,64,batch)==0);
    struct mos_work short_request={.handle={.slot=2},.request=10,.count=3};
    assert(source_reserve_budget(&source_model,&short_request,prompt,1)==0 && source_model.reserved_slots==source_kv_charge(3));
    assert(source_release(&source_model,&short_request)==0 && source_model.reserved_slots==0);
    /* Chunked prefill references only previous chunks, while qo indexes new
     * rows. A later decode uses all committed prefix and the current token. */
    w.position=0;w.request=2;assert(source_reserve_budget(&source_model,&w,prompt,128)==0);
    assert(source_prefill_quantum(&source_model,2,1,&w)==2);completion=0;
    assert(source_submit(&source_model,0,1,&w)==0 && posts==3);
    assert(qo[1]==2 && indptr[1]==0 && f->max_extend==2);
    completion=1;assert(source_poll(&source_model,out)==1 && source_model.positions[0]==2);
    w.position=2;completion=0;assert(source_submit(&source_model,0,1,&w)==0 && posts==4);
    assert(qo[1]==1 && f->max_extend==1 && indptr[1]==2);
    for(unsigned i=0;i<2;i++)assert(indices[i]==source_model.slot[0][i]);
    completion=1;assert(source_poll(&source_model,out)==1 && source_model.positions[0]==3);
    /* A mixed extend Step: the decode row leads and takes decode attention over
     * its whole cached prefix; another Request's prompt follows as extend rows. */
    struct mos_work fresh={.handle={.slot=1},.request=20,.count=3};uint32_t pair[2];
    assert(source_reserve_budget(&source_model,&fresh,prompt,128)==0);
    w.position=3;w.token=7;struct mos_work both[2]={w,fresh};
    assert(source_prefill_quantum(&source_model,64,2,both)==64);completion=0;
    assert(source_submit(&source_model,0,2,both)==0 && posts==5);
    assert(f->rows==4 && f->outputs==2 && f->max_extend==3 && f->decode_rows==1 && qo[0]==0 && qo[1]==3);
    /* Decode row 0 reads its 4 cached slots; the prompt (rows 1-3) has no prefix. */
    assert(indptr[0]==0 && indptr[1]==4 && indptr[2]==4 && indptr[3]==4 && source_model.indptr_used==4);
    assert(source_model.last[0]==0 && source_model.last[1]==3);
    uint64_t *mixed_ids=source_meta_cpu(&source_model,f->ids);
    assert(mixed_ids[0]==7 && mixed_ids[1]==10 && mixed_ids[3]==30);
    completion=1;assert(source_poll(&source_model,pair)==1 && source_model.positions[0]==4 && source_model.positions[1]==3);
    assert(source_release(&source_model,&fresh)==0);
    assert(source_release(&source_model,&w)==0);
    for(unsigned i=1;i<ARRAY_SIZE(source_model.kv_blocks);i++)assert(!source_model.kv_blocks[i].refs);
    w.position=0;w.request=3;assert(source_reserve_budget(&source_model,&w,prompt,128)==0);
    /* Admission already owns this Request's physical KV cells. Exhausting
     * unowned cells cannot invalidate or reallocate its accepted prefix. */
    source_model.free_block=source_model.free_blocks=0;
    assert(source_prefill_quantum(&source_model,w.count,1,&w)==(int)w.count);
    completion=0;
    assert(source_submit(&source_model,0,1,&w)==0 && posts==6 && source_model.pending);
    assert(source_model.positions[0]==0);
    completion=1;assert(source_poll(&source_model,out)==1 && source_model.positions[0]==w.count);
    /* A Request restores RAM-resident KV through two MMU fences and a copy
     * semaphore while retaining hot weights, regardless of its row count. */
    assert(source_release(&source_model,&w)==0);fixture_pool_init(&source_model);
    source_model.move_va=0x4700000000;
    assert(!mos_image_weight_plan(8192,4096,8192,sizeof(struct source_object),&source_model.weight_plan));
    struct source_object *objects[]={&source_model.kv,&source_model.weights};
    for(unsigned j=0;j<2;j++) {
        *objects[j]=(struct source_object){.allocated=true,.mapped=true,.tier=j?1:0,.bytes=8192,.va=0x4900000000+(u64)j*8192,.map=10+j,.id={.slot=100+j},.physical=(uintptr_t)malloc(8192)};
        bind_object_group(objects[j]);
        for(unsigned i=0;i<8192;i++)((u8 *)role_va(objects[j]->physical))[i]=(u8)(i*13+j*71);
    }
    w.request=4;completion=0;assert(source_reserve_budget(&source_model,&w,prompt,128)==0);
    assert(source_prefill_quantum(&source_model,64,1,&w)==64);
    assert(source_submit(&source_model,0,1,&w)==0 && source_model.step_queued && source_model.move_stage==1 && !source_model.pending);
    assert(source_release(&source_model,&w)==-EBUSY);assert(source_submit(&source_model,0,1,&w)==-EBUSY);
    move_until_forward();
    completion=1;assert(source_poll(&source_model,out)==1);assert(source_release(&source_model,&w)==0);
    for(unsigned j=0;j<2;j++) {
        assert(objects[j]->tier==1);
        for(unsigned i=0;i<8192;i++)assert(((u8 *)role_va(objects[j]->physical))[i]==(u8)(i*13+j*71));
    }
    /* The next prefill keeps the already-admitted KV and weights resident. */
    uint32_t large[512];for(unsigned i=0;i<512;i++)large[i]=i;
    w=(struct mos_work){.handle={.slot=0},.request=5,.count=512};
    completion=0;assert(source_reserve_budget(&source_model,&w,large,128)==0);assert(source_prefill_quantum(&source_model,512,1,&w)==512);
    assert(source_submit(&source_model,0,1,&w)==0 && !source_model.move_stage && source_model.pending);
    completion=1;assert(source_poll(&source_model,out)==1);assert(source_release(&source_model,&w)==0);
    for(unsigned j=0;j<2;j++) {
        assert(objects[j]->tier==1);
        for(unsigned i=0;i<8192;i++)assert(((u8 *)role_va(objects[j]->physical))[i]==(u8)(i*13+j*71));
    }
    /* A failed MMU publication after the data semaphore retains the accepted
     * Request and both backings; it must not publish a forward or release. */
    source_model.kv.tier=0;bind_object_group(&source_model.kv);
    w=(struct mos_work){.handle={.slot=0},.request=6,.count=3};
    completion=0;assert(source_reserve_budget(&source_model,&w,prompt,128)==0);assert(source_prefill_quantum(&source_model,64,1,&w)==64);
    assert(source_submit(&source_model,0,1,&w)==0);moving_ready=true;assert(source_poll(&source_model,out)==0);
    completion=1;assert(source_poll(&source_model,out)==0);
    moving_error=-EIO;
    assert(source_poll(&source_model,out)==-EIO && source_model.step_queued && source_model.move_stage==3);
    assert(source_release(&source_model,&w)==-EBUSY);moving_error=0;
    free(move_to);free(move_from);move_to=move_from=NULL;
    free(role_va(source_model.weights.physical));
    free(role_va(source_model.scratch.physical));
    free(source_model.forward.layers);source_model.forward.layers=NULL;
    free(role_va(source_model.frames.physical));free(role_va(source_model.frame_input.physical));free(role_va(source_model.metadata.physical));
    /* Resolve weights after Image backing has gone, using the Image's actual
     * file base rather than a hard-coded header size or stale RAM pointer. */
    const struct mos_native_tensor_source late_tensor={.name="late-weight",.offset=8224,.bytes=64};
    const struct source_image late_image={.tensors=&late_tensor,.tensor_count=1};
    struct source_instance late={.input=&late_image,.weight_file_offset=8192};
    assert(!mos_image_weight_plan(4096,4096,4096,sizeof(struct source_object),&late.weight_plan));
    late.weights.allocated=late.weights.mapped=true;
    late.weights.va=0x100000;late.weights.bytes=4096;bind_object_group(&late.weights);
    assert(!late.image.physical && source_tensor(&late,"late-weight")==0x100020);
    assert(source_weight_address(&late,8191,1)==0);
    assert(source_weight_address(&late,8192+4096-32,64)==0);
    puts("NATIVE_OWNER_HOST_PASS independent Instance state and serialized channel handoff; causal indices, failed staging, KV admission, pending ownership and exact ticket retirement; no GPU arithmetic");
}
