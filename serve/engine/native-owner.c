/* SPDX-License-Identifier: MIT */
/* One source-defined provider behind core/engine.c. All device storage comes
 * from the same ObjectMemory/PTE writer and actual producer-owned arena. */
#include "../platform/objects.h"
#include "../platform/native.h"
#include "../hw/m3/runtime.h"
#include "../gpu-native/native.h"
#include "native-image.h"
#include "native-forward.h"
#include "native-image-data.h"
#define SOURCE_KERNELS 28U
#define SOURCE_FRAMES 512U
#define SOURCE_FRAME_BYTES 4096U
#define SOURCE_COMMAND_BYTES 65536U
#define SOURCE_ROWS 8192U
#define SOURCE_KV_SLOTS 16385U
#ifdef MOS_CAPTURED_KV_SLOTS
#define SOURCE_STORAGE_SLOTS MOS_CAPTURED_KV_SLOTS
extern int mos_gpu_kv(u32,u64 *,u64 *);
#else
#define SOURCE_STORAGE_SLOTS SOURCE_KV_SLOTS
#endif
#define SOURCE_SEQUENCE 1152U
struct source_object {struct mos_object_id id;u64 physical,bytes,va,map;u32 tier;bool allocated,mapped;};
struct source_program {struct source_object object;struct mos_native_prepared entry;u8 bank[2048];bool ready;};
static struct {
    bool live,pending,image_held,context,step_queued;
    struct m3_owner_placement placement;
    struct mos_native_windows windows;
    struct mos_native_channel channel;
    u64 lease,next_va,ticket;
    struct source_object weights,kv,scratch,frames,metadata,image,local,move_guard,staging;
    u64 move_va,move_ticket,move_bytes,move_started;
    u32 move_stage,move_index,move_tier,wanted_tier;
    struct mos_native_local local_storage;
    struct source_program program[SOURCE_KERNELS+1];
    struct mos_native_forward forward;
    unsigned frames_used,words,ops,quantum,count;
    u32 release;
    u32 last[64],owners[64],positions[64],prompt[64][1024],slot[64][SOURCE_SEQUENCE];
    u32 credits[64],reserved_slots;
    struct mos_work work[64];u32 ends[64];
    bool used[SOURCE_STORAGE_SLOTS];
    /* Optional decode-only v5 counters. CPU emit is nested in compose;
     * device time includes kernel, semaphore and memory stalls, not pure math.
     * [1]post-observed [2]steps [3]metadata [4]compose [5]emit [6]post [7]poll
     * [8]Move elapsed [9]Move bytes [10]kernels [11]DMA bytes [12]acquires
     * [13]valid device clocks [14]device elapsed [15]invalid device clocks. */
    u64 times[16],posted_ns,gpu_start;
    bool profiling,profile_step,profile_timestamp;
} source_model;
static int source_retire_object(struct source_object *o);
static const char *const source_roles[]={"embedding","rms_norm","gemm","qk_norm","rope","kv_store",
    "attention1","attention2","add_rms_norm","silu","splitk","metadata","argmax","cast","prefill_attention",
    "prefill_qkv_gemm","prefill_output_gemm","prefill_gate_up_gemm","prefill_down_gemm",
    "gemv","gemm_w32_k128","gemm_w32_k64","gemm_w16_stage1","gemm_t64_k32_s6",
    "gemm_t128x64_k64","gemm_t128x64_k32","gemm_t64x128_k64","gemm_t128x256_k32"};
static int source_wait_map(u64 ticket) {
    u64 end=role_now_ns()+5ULL*1000000000;
    for (;;) {int rc=mos_role_gpu_poll(ticket);if(rc<0)return rc;if(rc==1)return 0;
        if(role_now_ns()>=end)return -ETIMEDOUT;role_pause();}
}
static int source_map(struct source_object *o,u64 va) {
    if(o->mapped || o->bytes&4095 || o->physical&4095 || va<source_model.placement.va || va-source_model.placement.va>source_model.placement.va_bytes ||
       o->bytes>source_model.placement.va_bytes-(va-source_model.placement.va) ||
       (source_model.move_va && (va>source_model.move_va || o->bytes>source_model.move_va-va)))return -EINVAL;
    int rc=mos_role_gpu_map(o->id,va,&o->map);if(rc)return rc;
    o->mapped=true;o->va=va;rc=source_wait_map(o->map);if(rc)return rc;
    if(o==&source_model.weights) {
        int granule=mos_role_gpu_mapping_granule(o->map);if(granule<0)return granule;
        pr_info("M5_NATIVE_OBJECT_MAP object=weights bytes=%llu granule=%d stable_va=%llx\n",o->bytes,granule,o->va);
    }
    return 0;
}
static int source_alloc(struct source_object *o,u32 tier,u32 kind,u64 bytes) {
    if(o->allocated || !bytes || bytes>~0ULL-4095)return -EINVAL;
    u64 alignment=bytes>=2ULL<<20?2ULL<<20:4096;
    if(bytes>~0ULL-(alignment-1))return -EINVAL;
    bytes=ALIGN(bytes,alignment);
    int rc=tier?mos_role_vram_alloc(kind,bytes,alignment,&o->id):mos_role_ram_alloc(kind,bytes,alignment,&o->id);
    if(rc)return rc;o->allocated=true;
    rc=mos_role_object_location(o->id,&o->physical,&o->bytes,&o->tier);if(rc)return rc;
    if(o->tier!=tier || o->bytes<bytes)return -EINVAL;
    if(tier && (o->physical<source_model.placement.vram ||
       o->physical-source_model.placement.vram>source_model.placement.vram_bytes ||
       o->bytes>source_model.placement.vram_bytes-(o->physical-source_model.placement.vram)))return -EINVAL;
    source_model.next_va=ALIGN(source_model.next_va,alignment);
    rc=source_map(o,source_model.next_va);if(rc)return rc;
    source_model.next_va+=o->bytes;
    if(!tier)memset(role_va(o->physical),0,o->bytes);
    return 0;
}
static u8 *source_frame(unsigned index) {return role_va(source_model.frames.physical+(u64)index*SOURCE_FRAME_BYTES);}
static u32 *source_commands(void) {return (void *)source_frame(SOURCE_FRAMES);}
static u64 source_signal_va(void) {return source_model.frames.va+(u64)SOURCE_FRAMES*SOURCE_FRAME_BYTES+SOURCE_COMMAND_BYTES;}
static u32 *source_signal(void) {return role_va(source_model.frames.physical+(u64)SOURCE_FRAMES*SOURCE_FRAME_BYTES+SOURCE_COMMAND_BYTES);}
static int source_reset_stream(void) {
    if(source_model.pending)return -EBUSY;
    source_model.frames_used=source_model.words=source_model.ops=source_model.release=0;return 0;
}
static int source_emit_inner(void *unused,const struct mos_native_model_op *op) {
    if(op->kind==2) {
        u64 va=op->destination;
        if(source_model.pending || !source_model.metadata.mapped || !op->copy_bytes ||
           op->copy_bytes>sizeof(op->parameters) || va&3 || va<source_model.metadata.va ||
           va-source_model.metadata.va>source_model.metadata.bytes ||
           op->copy_bytes>source_model.metadata.bytes-(va-source_model.metadata.va))return -EINVAL;
        memcpy(role_va(source_model.metadata.physical+va-source_model.metadata.va),op->parameters,op->copy_bytes);
        return 0;
    }
    u32 *push=source_commands();unsigned cursor=source_model.words;
    if(source_model.ops>=SOURCE_FRAMES || cursor+30>SOURCE_COMMAND_BYTES/4)return -ENOSPC;
    if(source_model.ops) {
        int rc=mos_native_acquire_pushbuffer(source_signal_va(),source_model.release,push+cursor);
        if(rc)return rc;cursor+=6;
    }
    if(source_model.release==~0U)return -EOVERFLOW;
    u32 release=source_model.release+1;int rc;
    if(op->kind==1) {
        struct mos_native_dma d={op->source,op->destination,source_signal_va(),op->copy_bytes,release};
        rc=mos_native_dma_pushbuffer(&d,push+cursor);if(rc)return rc;cursor+=17;
    } else if(op->kind==0) {
        if(op->role>=ARRAY_SIZE(source_roles) || source_model.frames_used==SOURCE_FRAMES)return -EINVAL;
        struct source_program *program=&source_model.program[op->role];
        if(!program->ready || op->parameter_bytes!=program->entry.parameter_bytes ||
           program->entry.constant0_bytes>2048)return -EINVAL;
        unsigned frame=source_model.frames_used;
        u8 *bank=source_frame(frame);u64 bank_va=source_model.frames.va+(u64)frame*SOURCE_FRAME_BYTES;
        memcpy(bank,program->bank,program->entry.constant0_bytes);
        struct mos_native_prepared p;
        rc=mos_native_rebind(&program->entry,bank_va,bank,2048,op->parameters,op->parameter_bytes,&source_model.windows,&p);
        if(rc)return rc;
        struct mos_native_launch l={.program=p.program,.code_bytes=p.code_bytes,.registers=p.registers,
            .shared_bytes=max_t(u32,1024,p.shared_section_bytes)+op->shared,.local_bytes=p.local_bytes,
            .release_address=source_signal_va(),.release_value=release};
        memcpy(l.constants,p.constants,sizeof(l.constants));memcpy(l.grid,op->grid,sizeof(l.grid));memcpy(l.block,op->block,sizeof(l.block));
        if(l.local_bytes) {
            if(!source_model.local.allocated || !source_model.local.mapped)return -EINVAL;
            rc=mos_native_qmd_with_local(&l,&source_model.local_storage,(u32 *)(bank+2048),bank,2048);if(rc)return rc;
            /* Bind the same pinned arena after earlier dependencies complete. */
            push[cursor++]=0x20012000;push[cursor++]=0xcec0;
            rc=mos_native_local_pushbuffer(&source_model.local_storage,push+cursor);if(rc)return rc;cursor+=7;
        } else {rc=mos_native_qmd(&l,(u32 *)(bank+2048),bank,2048);if(rc)return rc;}
        rc=mos_native_pushbuffer_with_windows(bank_va+2048,&source_model.windows,push+cursor);if(rc)return rc;
        cursor+=14;source_model.frames_used++;
    } else return -EINVAL;
    source_model.words=cursor;source_model.ops++;source_model.release=release;return 0;
}
static int source_emit(void *unused,const struct mos_native_model_op *op) {
    u64 begin=source_model.profile_step?role_now_ns():0;
    unsigned before=source_model.ops;
    int rc=source_emit_inner(unused,op);
    if(begin) {
        source_model.times[5]+=role_now_ns()-begin;
        if(!rc) {
            if(op->kind==0)source_model.times[10]++;
            if(op->kind==1)source_model.times[11]+=op->copy_bytes;
            if(op->kind!=2 && before)source_model.times[12]++;
        }
    }
    return rc;
}
static int source_post(void) {
    if(!source_model.ops || source_model.pending)return -EINVAL;
    u64 begin=source_model.profile_step?role_now_ns():0;
    if(begin) {
        source_signal()[2]=source_signal()[3]=0;
        source_model.posted_ns=begin;
        source_model.gpu_start=mos_gpu_clock();
    }
    wmb();
    int rc=mos_native_post(&source_model.channel,source_model.frames.va+(u64)SOURCE_FRAMES*SOURCE_FRAME_BYTES,
        source_model.words,source_signal(),source_model.release,&source_model.ticket);
    if(begin)source_model.times[6]+=role_now_ns()-begin;
    if(!rc)source_model.pending=true;return rc;
}
static int source_poll_stream(void) {
    if(!source_model.pending)return -EINVAL;
    u64 begin=source_model.profile_step?role_now_ns():0;
    int rc=mos_native_poll(&source_model.channel,source_model.ticket);
    if(begin)source_model.times[7]+=role_now_ns()-begin;
    if(rc==1)source_model.pending=false;
    return rc;
}
static int source_copy_sync(u64 from,u64 to,u32 bytes) {
    int rc=source_reset_stream();if(rc)return rc;
    struct mos_native_model_op op={.kind=1,.source=from,.destination=to,.copy_bytes=bytes};
    rc=source_emit(NULL,&op);if(rc)return rc;rc=source_post();if(rc)return rc;
    u64 end=role_now_ns()+10ULL*1000000000;
    while((rc=source_poll_stream())==0) {if(role_now_ns()>=end)return -ETIMEDOUT;role_pause();}
    return rc==1?0:rc;
}
#include "native-relocation.c"
static int source_image_acquire(void) {
    if(source_model.image_held)return 0;
    u64 bytes;int rc=role_gpu_image_acquire(&source_model.image.id,&bytes);if(rc)return rc;
    source_model.image_held=true;
    struct source_object *o=&source_model.image;
    rc=mos_role_object_location(o->id,&o->physical,&o->bytes,&o->tier);if(rc)return rc;
    if(o->tier || o->bytes<bytes)return -EINVAL;
    /* The byte count is logical input size, distinct from the rounded object. */
    if(bytes!=MOS_NATIVE_IMAGE_BYTES || bytes<sizeof(struct mos_native_model_header))return -EINVAL;
    const struct mos_native_model_header *h=role_va(o->physical);
    if(memcmp(h,native_expected_header,sizeof(native_expected_header)) || memcmp(h->magic,"MOSNAT01",8) || h->version!=2 || h->header_bytes!=4096 ||
       h->attention_backend!=1 || h->attention_maximum!=MOS_NATIVE_ATTENTION_MAXIMUM ||
       h->bytes!=bytes || h->weights_offset!=4096 || h->tensors!=ARRAY_SIZE(native_tensor_sources) ||
       h->programs!=ARRAY_SIZE(native_program_sources) || h->programs_offset>bytes ||
       h->programs_bytes>bytes-h->programs_offset || bytes-h->programs_offset-h->programs_bytes>=4096 || h->rope_offset<h->weights_offset ||
       h->rope_offset-h->weights_offset<h->weights_bytes || h->rope_offset>h->programs_offset ||
       h->rope_bytes>h->programs_offset-h->rope_offset)return -EINVAL;
    return 0;
}
/* The component input remains deliberately unable to enter model serving. */
static int source_image_present(void) {
    struct mos_object_id id;u64 bytes,physical,capacity;u32 tier;
    int rc=role_gpu_image_acquire(&id,&bytes);if(rc)return rc;
    rc=mos_role_object_location(id,&physical,&capacity,&tier);
    int present=!rc && !tier && bytes>=8 && capacity>=bytes && !memcmp(role_va(physical),"MOSNAT01",8);
    int put=role_gpu_image_put();return rc?rc:put?put:present;
}
static int source_program_load(unsigned index,const struct mos_native_program_source *input,u64 fault) {
    if(input->offset>MOS_NATIVE_IMAGE_BYTES || input->bytes>MOS_NATIVE_IMAGE_BYTES-input->offset)return -EINVAL;
    const u8 *elf=role_va(source_model.image.physical+input->offset);size_t bytes;
    int rc=mos_native_module_bytes(elf,input->bytes,&bytes);if(rc)return rc;
    struct source_program *p=&source_model.program[index];
    /* Immutable instructions belong in cached VID memory. Shared SYS mappings
     * remain uncached for CPU rewrite coherence; never relax their policy.
     * Relocate against the final owned VA in CPU staging, then copy/fence it. */
    rc=source_alloc(&p->object,1,4,bytes);if(rc)return rc;
    if(!source_model.staging.mapped || p->object.bytes>source_model.staging.bytes ||
       p->object.bytes>~0U)return -EINVAL;
    const struct mos_native_symbol symbol={(const u8 *)"__assertfail",12,fault};
    memset(role_va(source_model.staging.physical),0,source_model.staging.bytes);
    rc=mos_native_load(elf,input->bytes,p->object.va,role_va(source_model.staging.physical),source_model.staging.bytes,
        fault?&symbol:NULL,fault?1:0);if(rc)return rc;
    rc=source_copy_sync(source_model.staging.va,p->object.va,p->object.bytes);if(rc)return rc;
    if(input->function_only) {p->ready=true;return 0;}
    rc=mos_native_entry_template(elf,input->bytes,(const u8 *)input->entry,strlen(input->entry),p->object.va,
        source_model.frames.va,p->bank,sizeof(p->bank),&source_model.windows,&p->entry);
    if(!rc)p->ready=true;return rc;
}
static u64 source_tensor(const char *name) {
    for(unsigned i=0;i<ARRAY_SIZE(native_tensor_sources);i++) {
        const struct mos_native_tensor_source *s=&native_tensor_sources[i];
        if(strcmp(s->name,name))continue;
        if(s->offset<4096 || s->offset-4096>source_model.weights.bytes ||
           s->bytes>source_model.weights.bytes-(s->offset-4096))return 0;
        return source_model.weights.va+s->offset-4096;
    }
    return 0;
}
static u64 source_scratch(u64 *cursor,u64 bytes) {
    bytes=ALIGN(bytes,4096);
    if(*cursor>source_model.scratch.bytes || bytes>source_model.scratch.bytes-*cursor)return 0;
    u64 va=source_model.scratch.va+*cursor;*cursor+=bytes;return va;
}
static u64 source_meta(u64 *cursor,u64 bytes) {
    bytes=ALIGN(bytes,4096);
    if(*cursor>source_model.metadata.bytes || bytes>source_model.metadata.bytes-*cursor)return 0;
    u64 va=source_model.metadata.va+*cursor;*cursor+=bytes;return va;
}
static void *source_meta_cpu(u64 va) {
    return role_va(source_model.metadata.physical+va-source_model.metadata.va);
}
static int source_take_channel(void) {
    if(source_model.lease)return 0;
    struct mos_native_aliases inherited;int rc=m3_native_channel_acquire(&inherited,&source_model.lease);if(rc)return rc;
    struct mos_native_channel_aliases aliases;static_assert(sizeof(inherited)==sizeof(aliases));memcpy(&aliases,&inherited,sizeof(aliases));
    return mos_native_channel_init(&source_model.channel,&aliases);
}
static int source_drop_channel(void) {
    if(!source_model.lease)return 0;
    if(source_model.pending || source_model.move_stage || source_model.step_queued)return -EBUSY;
    int rc=m3_native_channel_release(source_model.lease,mos_native_put(&source_model.channel));
    if(!rc)source_model.lease=0;return rc;
}
static int source_load(void) {
    if(source_model.live)return 0;
    int rc=source_image_acquire();if(rc)return rc;
    rc=m3_gpu_placement(&source_model.placement);if(rc)return rc;
    if(source_model.placement.version!=M3_OWNER_PLACEMENT_VERSION ||
       source_model.placement.va&((1ULL<<32)-1) || source_model.placement.va_bytes<=8ULL<<30 ||
       source_model.placement.va>=1ULL<<40)return -EINVAL;
    source_model.windows=(struct mos_native_windows){source_model.placement.va+(4ULL<<30),source_model.placement.va};
    source_model.next_va=source_model.placement.va+(8ULL<<30);
    /* Keep one explicit 2-GiB interval inside the actual producer reservation
     * for an object-sized copy alias. Ordinary allocations never enter it. */
    if(source_model.placement.va_bytes<12ULL<<30 || source_model.placement.va_bytes&((2ULL<<20)-1))return -EINVAL;
    source_model.move_va=source_model.placement.va+source_model.placement.va_bytes-(2ULL<<30);
    rc=source_take_channel();if(rc)return rc;
    rc=source_alloc(&source_model.frames,0,4,(u64)SOURCE_FRAMES*SOURCE_FRAME_BYTES+SOURCE_COMMAND_BYTES+4096);if(rc)return rc;
    size_t staging_bytes=0;
    for(unsigned i=0;i<ARRAY_SIZE(native_program_sources);i++) {
        const struct mos_native_program_source *input=&native_program_sources[i];size_t bytes;
        if(input->offset>MOS_NATIVE_IMAGE_BYTES || input->bytes>MOS_NATIVE_IMAGE_BYTES-input->offset)return -EINVAL;
        rc=mos_native_module_bytes(role_va(source_model.image.physical+input->offset),input->bytes,&bytes);if(rc)return rc;
        if(bytes>staging_bytes)staging_bytes=bytes;
    }
    rc=source_alloc(&source_model.staging,0,4,staging_bytes);if(rc)return rc;
    const struct mos_native_program_source *fault=NULL;
    for(unsigned i=0;i<ARRAY_SIZE(native_program_sources);i++)if(!strcmp(native_program_sources[i].role,"assertfail"))fault=&native_program_sources[i];
    if(!fault || !fault->function_only)return -EINVAL;
    rc=source_program_load(SOURCE_KERNELS,fault,0);if(rc)return rc;
    size_t offset;const u8 *elf=role_va(source_model.image.physical+fault->offset);
    rc=mos_native_function_offset(elf,fault->bytes,(const u8 *)"__assertfail",12,&offset);if(rc)return rc;
    u64 fault_va=source_model.program[SOURCE_KERNELS].object.va+offset;
    for(unsigned i=0;i<ARRAY_SIZE(source_roles);i++) {
        const struct mos_native_program_source *input=NULL;
        for(unsigned j=0;j<ARRAY_SIZE(native_program_sources);j++)
            if(!strcmp(native_program_sources[j].role,source_roles[i]))input=&native_program_sources[j];
        if(!input || input->function_only)return -EINVAL;
        rc=source_program_load(i,input,fault_va);
        if(rc){pr_err("M6_NATIVE_MODEL_INPUT_FAIL role=%s status=%d\n",input->role,rc);return rc;}
        pr_info("M6_NATIVE_MODEL_PROGRAM role=%s bytes=%llu parameter_bytes=%u tier=%u\n",input->role,source_model.program[i].object.bytes,source_model.program[i].entry.parameter_bytes,source_model.program[i].object.tier);
        if(i==MOS_NATIVE_METADATA_ROLE && (input->max_sequences< SOURCE_ROWS || input->dynamic_shared!=16))return -EINVAL;
    }
    /* No program or frame points at staging after the final copy release.
     * Retire its mapping through the MMU fence before returning its RAM. */
    rc=source_retire_object(&source_model.staging);if(rc)return rc;
    const struct mos_native_model_header *header=role_va(source_model.image.physical);
    u64 weight_bytes=header->programs_offset-header->weights_offset;
    if(weight_bytes>~0U)return -EINVAL;
    rc=source_alloc(&source_model.weights,1,0,weight_bytes);if(rc)return rc;
    rc=source_alloc(&source_model.metadata,0,0,(u64)SOURCE_ROWS*(SOURCE_SEQUENCE*8+128)+65536);if(rc)return rc;
    rc=source_alloc(&source_model.move_guard,0,0,5*4096);if(rc)return rc;
    /* Reuse this retired temporary VA for the live KV/scratch below. The PTE
     * writer retains empty private tables; monotonically burning new VAs can
     * otherwise consume its bounded directory despite little live storage. */
    u64 temporary=ALIGN(source_model.next_va,2ULL<<20);
    rc=source_map(&source_model.image,temporary);if(rc)return rc;
    pr_info("M6_NATIVE_MODEL_UPLOAD bytes=%llu source=%llx destination=%llx owned_bytes=%llu\n",weight_bytes,temporary+header->weights_offset,source_model.weights.va,source_model.weights.bytes);
    rc=source_copy_sync(temporary+header->weights_offset,source_model.weights.va,weight_bytes);if(rc)return rc;
    rc=mos_role_gpu_unmap(source_model.image.map);if(rc)return rc;
    rc=source_wait_map(source_model.image.map);if(rc)return rc;source_model.image.mapped=false;
    source_model.next_va=temporary;
    pr_info("M6_NATIVE_MODEL_UPLOAD_PASS bytes=%llu release=%u\n",weight_bytes,*source_signal());
#ifndef MOS_CAPTURED_KV_SLOTS
    rc=source_alloc(&source_model.kv,1,1,(u64)28*2*SOURCE_KV_SLOTS*2048);if(rc)return rc;
#endif
    rc=source_alloc(&source_model.scratch,1,0,512ULL<<20);if(rc)return rc;
    /* Upstream extend attention spills32B/lane. Reserve a complete arena for
     * 512 TPC slots * 2 SM * 64 warps * 32 lanes, before accepting any launch.
     * This is a safe capacity ceiling, not a physical SM/topology claim. */
    source_model.next_va=ALIGN(source_model.next_va,1ULL<<17);
    rc=source_alloc(&source_model.local,1,0,64ULL<<20);if(rc)return rc;
    source_model.local_storage=(struct mos_native_local){source_model.local.va,source_model.local.bytes,32,512};
    struct mos_native_forward *f=&source_model.forward;
    f->kv_slots=SOURCE_STORAGE_SLOTS;f->max_sequences=8192;f->metadata_shared=16;
    /* Keep SGLang's live split policy on the producer's checked device
     * resources. A one-unit substitute changes the numerical reduction. */
    f->device_cores=MOS_NATIVE_DEVICE_CORES;f->down_splits=8;f->epsilon_bits=0x358637bd;f->attention_maximum=MOS_NATIVE_ATTENTION_MAXIMUM;
    f->embedding=source_tensor("model.embed_tokens.weight");f->head=source_tensor("lm_head.weight");
    f->rope=source_tensor("rotary.cos_sin");f->final_norm=source_tensor("model.norm.weight");
    if(!f->embedding || !f->head || !f->rope || !f->final_norm)return -EINVAL;
    for(unsigned i=0;i<28;i++) {
        struct mos_native_layer *l=&f->layers[i];char name[96];
#define SOURCE_WEIGHT(field,suffix) do {snprintf(name,sizeof(name),"model.layers.%u." suffix,i);l->field=source_tensor(name);if(!l->field)return -EINVAL;} while(0)
        SOURCE_WEIGHT(input_norm,"input_layernorm.weight");SOURCE_WEIGHT(qkv_weight,"self_attn.qkv_proj.weight");
        SOURCE_WEIGHT(q_norm,"self_attn.q_norm.weight");SOURCE_WEIGHT(k_norm,"self_attn.k_norm.weight");
        SOURCE_WEIGHT(output_weight,"self_attn.o_proj.weight");SOURCE_WEIGHT(post_norm,"post_attention_layernorm.weight");
        SOURCE_WEIGHT(gate_up_weight,"mlp.gate_up_proj.weight");SOURCE_WEIGHT(down_weight,"mlp.down_proj.weight");
#undef SOURCE_WEIGHT
#ifdef MOS_CAPTURED_KV_SLOTS
        rc=mos_gpu_kv(i,&l->k,&l->v);if(rc)return rc;
#else
        l->k=source_model.kv.va+(u64)i*2*SOURCE_KV_SLOTS*2048;l->v=l->k+(u64)SOURCE_KV_SLOTS*2048;
#endif
    }
    u64 cursor=0;
#define SOURCE_BUFFER(field,bytes) do {f->field=source_scratch(&cursor,bytes);if(!f->field)return -ENOSPC;} while(0)
    SOURCE_BUFFER(residual,(u64)SOURCE_ROWS*2048);SOURCE_BUFFER(hidden,(u64)SOURCE_ROWS*2048);
    SOURCE_BUFFER(qkv,(u64)SOURCE_ROWS*8192);SOURCE_BUFFER(attention,(u64)SOURCE_ROWS*4096);
    SOURCE_BUFFER(gate_up,(u64)SOURCE_ROWS*12288);SOURCE_BUFFER(activation,(u64)SOURCE_ROWS*6144);
    /* Decode has at most64 Request rows; prefill uses extend attention and
     * does not allocate decode partials per new token. This leaves the
     * source8192-row prefill chunk inside the declared4GiB arena. */
    SOURCE_BUFFER(mid,64ULL*16*8*128*4);SOURCE_BUFFER(lse,64ULL*16*8*4);
    SOURCE_BUFFER(partial,(u64)SOURCE_ROWS*1024*8*2);SOURCE_BUFFER(selected,64*2048);
    SOURCE_BUFFER(logits,64*151936*2);SOURCE_BUFFER(logits_f32,64*151936*4);SOURCE_BUFFER(counters,4096);
    pr_info("M6_NATIVE_MODEL_CAPACITY rows=%u scratch_used=%llu scratch_owned=%llu kv_owned=%llu local_owned=%llu\n",
        SOURCE_ROWS,cursor,source_model.scratch.bytes,source_model.kv.bytes,source_model.local.bytes);
#undef SOURCE_BUFFER
    cursor=0;
#define SOURCE_META(field,bytes) do {f->field=source_meta(&cursor,bytes);if(!f->field)return -ENOSPC;} while(0)
    SOURCE_META(ids,SOURCE_ROWS*8);SOURCE_META(positions,SOURCE_ROWS*8);SOURCE_META(slots,SOURCE_ROWS*8);
    SOURCE_META(lengths,SOURCE_ROWS*4);SOURCE_META(indptr,(SOURCE_ROWS+1)*4);
    SOURCE_META(indices,(u64)SOURCE_ROWS*SOURCE_SEQUENCE*8);SOURCE_META(splits,SOURCE_ROWS*4);
    SOURCE_META(uneven,4096);SOURCE_META(tokens,64*8);SOURCE_META(counter_zero,64*4);SOURCE_META(qo,65*8);
#undef SOURCE_META
    rc=source_drop_channel();if(rc)return rc;
    /* Programs and tensors now have their own backing. The temporary input
     * mapping and every upload have fenced; no CPU/ELF user remains. */
    rc=role_gpu_image_put();if(rc)return rc;source_model.image_held=false;
    rc=role_gpu_image_release();if(rc)return rc;
    memset(&source_model.image,0,sizeof(source_model.image));
    source_model.used[0]=true;source_model.live=true;
    pr_info("M6_NATIVE_MODEL_LOADED source_weights=%llu kernel_roles=28 layers=28 rm_linked=0 captured_graph=0\n",weight_bytes);
    return 0;
}
static int source_admit_check(u32 count,const struct mos_submission *items) {
    if(!source_model.live || !count || count>64 || !items)return -EINVAL;
    u64 need=0;
    for(unsigned i=0;i<count;i++) {
        if(!items[i].count || items[i].count>1024 || !items[i].budget || items[i].budget>128)return -EINVAL;
        need+=(u64)items[i].count+items[i].budget-1;
    }
    if(need>SOURCE_KV_SLOTS-1)return -EMSGSIZE;
    return need>SOURCE_KV_SLOTS-1-source_model.reserved_slots?-ENOSPC:0;
}
static int source_reserve_budget(const struct mos_work *w,const u32 *prompt,u32 budget) {
    unsigned owner=w->handle.slot;
    if(!source_model.live || owner>=64 || !w->request || source_model.owners[owner] ||
       !w->count || w->count>1024 || !prompt || !budget || budget>128)return -EINVAL;
    for(unsigned i=0;i<w->count;i++)if(prompt[i]>=151936)return -EINVAL;
    u32 need=w->count+budget-1;
    if(need>SOURCE_KV_SLOTS-1-source_model.reserved_slots)return -ENOSPC;
    source_model.credits[owner]=need;source_model.reserved_slots+=need;
    memcpy(source_model.prompt[owner],prompt,w->count*4);source_model.owners[owner]=w->request;
#ifdef MOS_CAPTURED_KV_SLOTS
    /* Both programs address the same Request bank; no KV copy on a switch. */
    for(u32 p=0;p<need;p++) {
        u32 slot=owner*SOURCE_SEQUENCE+p+1;
        source_model.slot[owner][p]=slot;source_model.used[slot]=true;
    }
#endif
    source_model.positions[owner]=0;return 0;
}
static int source_reserve(const struct mos_work *w,const u32 *prompt) {
    return source_reserve_budget(w,prompt,128);
}
static int source_release(const struct mos_work *w) {
    unsigned owner=w->handle.slot;
    if(owner>=64 || source_model.owners[owner]!=w->request)return -EINVAL;
    if(source_model.step_queued)
        for(unsigned i=0;i<source_model.count;i++)
            if(source_model.work[i].handle.slot==owner)return -EBUSY;
    for(unsigned i=0;i<SOURCE_SEQUENCE;i++) {
        u32 slot=source_model.slot[owner][i];
        if(slot) {if(slot>=SOURCE_STORAGE_SLOTS || !source_model.used[slot])return -EINVAL;
            source_model.used[slot]=false;source_model.slot[owner][i]=0;}
    }
    if(!source_model.credits[owner] || source_model.credits[owner]>source_model.reserved_slots)return -EINVAL;
    source_model.reserved_slots-=source_model.credits[owner];source_model.credits[owner]=0;
    source_model.owners[owner]=source_model.positions[owner]=0;return 0;
}
static int source_prefill_quantum(u32 requested,u32 count,const struct mos_work *w) {
    if(!requested || !count || count>64 || source_model.step_queued)return -EINVAL;
    for(unsigned i=0;i<count;i++)if(w[i].position>=w[i].count)return -EINVAL;
    source_model.quantum=min_t(u32,requested,SOURCE_ROWS/count);return source_model.quantum;
}
static int source_submit(u32 phase,u32 count,const struct mos_work *w) {
    u64 begin=source_model.profiling && phase==1?role_now_ns():0;
    if(!source_model.live || source_model.step_queued)return -EBUSY;
    source_model.profile_step=false;
    if(!w || !count || count>64 || phase>1 || (!phase && !source_model.quantum))return -EINVAL;
    struct mos_native_forward *f=&source_model.forward;unsigned rows=0;bool seen[64]={0};
    for(unsigned i=0;i<count;i++) {
        unsigned owner=w[i].handle.slot;
        if(owner>=64 || seen[owner] || source_model.owners[owner]!=w[i].request ||
           w[i].position!=source_model.positions[owner] || w[i].position>=SOURCE_SEQUENCE ||
           (!phase && w[i].position>=w[i].count) || (phase && (w[i].position<w[i].count || w[i].token>=151936)))return -EINVAL;
        seen[owner]=true;
        unsigned length=phase?1:min(w[i].count-w[i].position,source_model.quantum);
        if(length>SOURCE_ROWS-rows || length>SOURCE_SEQUENCE-w[i].position)return -ENOSPC;
        rows+=length;source_model.last[i]=rows-1;source_model.ends[i]=w[i].position+length;
        if(source_model.ends[i]>source_model.credits[owner])return -ENOSPC;
    }
    u64 *ids=source_meta_cpu(f->ids),*positions=source_meta_cpu(f->positions),*slots=source_meta_cpu(f->slots);
    u64 *indices=source_meta_cpu(f->indices);u32 *lengths=source_meta_cpu(f->lengths),*indptr=source_meta_cpu(f->indptr);
    u64 *qo=source_meta_cpu(f->qo);qo[0]=0;
    unsigned row=0,index=0;indptr[0]=0;
    f->max_extend=0;
    for(unsigned i=0;i<count;i++) {
        unsigned owner=w[i].handle.slot;
        f->max_extend=max_t(u32,f->max_extend,source_model.ends[i]-w[i].position);
        if(!phase) {
            for(unsigned t=0;t<w[i].position;t++) {
                u32 slot=source_model.slot[owner][t];if(!slot)return -EINVAL;
                if(index>=SOURCE_ROWS*SOURCE_SEQUENCE)return -ENOSPC;
                indices[index++]=slot;
            }
            indptr[i+1]=index;
        }
        for(unsigned p=w[i].position;p<source_model.ends[i];p++) {
            if(!source_model.slot[owner][p]) {
                unsigned slot=1;while(slot<SOURCE_KV_SLOTS && source_model.used[slot])slot++;
                if(slot==SOURCE_KV_SLOTS)return -ENOSPC;
                source_model.slot[owner][p]=slot;source_model.used[slot]=true;
            }
            ids[row]=phase?w[i].token:source_model.prompt[owner][p];positions[row]=p;
            slots[row]=source_model.slot[owner][p];lengths[row]=p+1;
            if(phase) {
                for(unsigned t=0;t<=p;t++) {
                    u32 slot=source_model.slot[owner][t];if(!slot)return -EINVAL;
                    if(index>=SOURCE_ROWS*SOURCE_SEQUENCE)return -ENOSPC;
                    indices[index++]=slot;
                }
                indptr[row+1]=index;
            }
            row++;
        }
        qo[i+1]=row;
    }
    int rc=source_take_channel();if(rc)return rc;
    rc=source_reset_stream();if(rc)return rc;
    f->rows=rows;f->outputs=count;f->phase=phase;
    /* Reused upstream multi-CTA argmax counters are inputs, not completion
     * fences. Never clear them while a preceding Step can still write them. */
    memset(source_meta_cpu(f->counter_zero),0,4096);
    memcpy(source_model.work,w,count*sizeof(*w));source_model.count=count;
    /* Current work determines residency, with one decision per Step. A sparse
     * batch uses shared RAM; wide batches or a large prefill make both objects
     * GPU-resident. This is an initial policy, not a tuned performance claim. */
    if(begin)source_model.times[3]+=role_now_ns()-begin;
    source_model.wanted_tier=count>=8 || rows>=512;
    rc=source_move_next();if(rc<0)return rc;
    if(rc>0){source_model.step_queued=true;return 0;}
    rc=source_compute_post();
    if(!rc)source_model.step_queued=true;
    return rc;
}
static int source_poll(u32 *out) {
    if(source_model.move_stage) {
        int moved=source_move_poll();if(moved<=0)return moved;
        moved=source_move_next();if(moved<0)return moved;if(moved>0)return 0;
        moved=source_compute_post();if(moved)return moved;
        return 0;
    }
    int rc=source_poll_stream();if(rc!=1)return rc;
    u64 *tokens=source_meta_cpu(source_model.forward.tokens);
    for(unsigned i=0;i<source_model.count;i++)if(tokens[i]>=151936)return -EIO;
    for(unsigned i=0;i<source_model.count;i++) {
        out[i]=tokens[i];unsigned owner=source_model.work[i].handle.slot;source_model.positions[owner]=source_model.ends[i];
    }
    if(source_model.profile_step) {
        u64 elapsed=role_now_ns()-source_model.posted_ns;
        u64 timestamp=((u64)source_signal()[3]<<32)|source_signal()[2];
        source_model.times[1]+=elapsed;source_model.times[2]++;
        if(source_model.profile_timestamp && source_model.gpu_start &&
           timestamp>source_model.gpu_start && timestamp-source_model.gpu_start<=elapsed+1000000) {
            source_model.times[13]++;source_model.times[14]+=timestamp-source_model.gpu_start;
        } else source_model.times[15]++;
        source_model.profile_step=false;
    }
    source_model.step_queued=false;
    rc=source_drop_channel();return rc?rc:1;
}
static int source_retire_object(struct source_object *o) {
    if(o->mapped) {int rc=mos_role_gpu_unmap(o->map);if(rc)return rc;
        rc=source_wait_map(o->map);if(rc)return rc;o->mapped=false;}
    if(o->allocated) {int rc=mos_role_object_free(o->id);if(rc)return rc;o->allocated=false;}
    return 0;
}
static int source_unload(void) {
    if(source_model.pending || source_model.step_queued || source_model.move_stage)return -EBUSY;
    for(unsigned i=0;i<64;i++)if(source_model.owners[i])return -EBUSY;
    int rc=source_drop_channel();if(rc)return rc;
    struct source_object *objects[]={&source_model.staging,&source_model.local,&source_model.scratch,&source_model.kv,&source_model.metadata,&source_model.weights,&source_model.move_guard};
    for(unsigned i=0;i<ARRAY_SIZE(objects);i++){rc=source_retire_object(objects[i]);if(rc)return rc;}
    for(unsigned i=SOURCE_KERNELS+1;i;i--){rc=source_retire_object(&source_model.program[i-1].object);if(rc)return rc;}
    rc=source_retire_object(&source_model.frames);if(rc)return rc;
    if(source_model.image_held){rc=role_gpu_image_put();if(rc)return rc;}
    memset(&source_model,0,sizeof(source_model));return 0;
}
