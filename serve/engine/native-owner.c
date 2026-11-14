/* SPDX-License-Identifier: MIT */
/* One source-defined provider behind core/engine.c. All device storage comes
 * from the same ObjectMemory/PTE writer and actual producer-owned arena. */
#include "../platform/objects.h"
#include "../platform/profile.h"
#include "../platform/native.h"
#include "../platform/training.h"
#include "../hw/m3/runtime.h"
#include "../gpu-native/native.h"
#include "../hw/copy-engine-transfer.h"
#include "native-image.h"
#include "native-descriptor.h"
#include "native-descriptor-read.h"
#include "native-descriptor-qwen.h"
#include "native-image-read.h"
#include "../memory/placement.h"
#include "../memory/move.h"
#include "native-forward.h"
#include "native-vllm.h"
#include "native-vllm-plan.h"
#include "native-image-data.h"
#include "training-state-data.h"
#ifndef MOS_NATIVE_PROGRAM_FAMILY
#define MOS_NATIVE_PROGRAM_FAMILY 0U /* retained legacy generated metadata */
#endif
#define SOURCE_KERNELS 28U
#define SOURCE_BASE_PROGRAM_ROLES (SOURCE_KERNELS+17U)
#if MOS_TRAINING_EXTRA_ROLES
#define SOURCE_PROGRAM_ROLES (SOURCE_BASE_PROGRAM_ROLES+MOS_TRAINING_EXTRA_ROLES)
#else
#define SOURCE_PROGRAM_ROLES SOURCE_BASE_PROGRAM_ROLES
#endif
#ifndef MOS_TRAINING_LAUNCHES
#define MOS_TRAINING_LAUNCHES 0U
#endif
#if MOS_TRAINING_PROGRAMS > SOURCE_PROGRAM_ROLES
#define SOURCE_TRAINING_GROUPS MOS_TRAINING_PROGRAMS
#else
#define SOURCE_TRAINING_GROUPS SOURCE_PROGRAM_ROLES
#endif
#define SOURCE_FAULT_ROLE SOURCE_PROGRAM_ROLES
#define SOURCE_VLLM_GROUPS 16U
#ifndef MOS_NATIVE_RUNTIME_ONLY
#if MOS_NATIVE_PROGRAM_FAMILY == 1
#define SOURCE_FRAMES (512U*SOURCE_VLLM_GROUPS)
#define SOURCE_VLLM_METADATA (SOURCE_VLLM_GROUPS*65536U)
#define SOURCE_VLLM_SCRATCH ((u64)SOURCE_ROWS*(4*SOURCE_HIDDEN_BYTES+SOURCE_QUERY_BYTES+MOS_NATIVE_KV_HEADS*MOS_NATIVE_HEAD_DIM*2)+(16ULL<<20))
#else
#define SOURCE_FRAMES ((MOS_NATIVE_LAYERS+1U)*SOURCE_KERNELS)
#define SOURCE_VLLM_METADATA 0U
#define SOURCE_VLLM_SCRATCH 0ULL
#endif
#define SOURCE_QMD_OFFSET (SOURCE_FRAMES*SOURCE_CONSTANT_BYTES)
#define SOURCE_COMMAND_BYTES (SOURCE_FRAMES*30U*sizeof(u32))
#endif
#define SOURCE_TRAINING_FRAMES 1024U
#define SOURCE_FRAME_BYTES 2560U
#define SOURCE_CONSTANT_BYTES 2048U
#define SOURCE_QMD_BYTES (SOURCE_FRAME_BYTES-SOURCE_CONSTANT_BYTES)
static_assert(SOURCE_QMD_BYTES==512,"frame staging extents");
/* Each retained leaf type needs its own object-sized copy interval. A large
 * object can still use4KiB leaves when producer directories already exist. */
#define SOURCE_COPY_ALIAS_BYTES (2*source_copy_alias_span(model))
#define SOURCE_REQUESTS MOS_REQUEST_CAPACITY
/* Prefix index metadata has its own owner, outside the dispatch row table. */
#define SOURCE_OWNERS (SOURCE_REQUESTS+1U)
#ifndef MOS_NATIVE_RUNTIME_ONLY
#define SOURCE_ROWS MOS_NATIVE_ROWS
#define SOURCE_SEQUENCE MOS_NATIVE_MAX_SEQUENCE
#define SOURCE_KV_SLOTS MOS_NATIVE_KV_SLOTS
#ifdef MOS_CAPTURED_KV_SLOTS
#define SOURCE_STORAGE_SLOTS ((SOURCE_KV_SLOTS>MOS_CAPTURED_KV_SLOTS)?SOURCE_KV_SLOTS:MOS_CAPTURED_KV_SLOTS)
extern int mos_gpu_kv(u32,u64 *,u64 *);
#else
#define SOURCE_STORAGE_SLOTS SOURCE_KV_SLOTS
#endif
/* Allocation granularity, independent of the kernel's per-token index ABI.
 * Cell zero remains the kernels' sentinel; complete blocks start at cell one. */
#define SOURCE_KV_BLOCKS ((SOURCE_STORAGE_SLOTS-1)/SOURCE_KV_BLOCK_TOKENS)
#endif
#define SOURCE_KV_BLOCK_TOKENS 16U
struct source_kv_block {u32 refs,next;};
/* Native KV is backed elastically (quote 186, one VRAM budget): its VA spans
 * every slot, and physical VRAM is mapped per chunk of slots, one piece per
 * layer and K/V half, as admitted Requests need blocks; it is unmapped again
 * when the model idles or parks. Other models keep what Qwen does not use. */
#define SOURCE_KV_CHUNK_BYTES (2ULL<<20)
#ifndef MOS_NATIVE_RUNTIME_ONLY
#define SOURCE_KV_CHUNK_TOKENS ((u32)(SOURCE_KV_CHUNK_BYTES/MOS_NATIVE_KV_CELL_BYTES))
#define SOURCE_KV_CHUNKS ((SOURCE_STORAGE_SLOTS+SOURCE_KV_CHUNK_TOKENS-1)/SOURCE_KV_CHUNK_TOKENS+1)
/* Each layer's K and V half starts on a chunk boundary, so a chunk maps
 * whole 2 MiB pages; the halves' stride is host-side layout only. */
#define SOURCE_KV_REGION ((((u64)SOURCE_KV_SLOTS*MOS_NATIVE_KV_CELL_BYTES)+SOURCE_KV_CHUNK_BYTES-1)&~(SOURCE_KV_CHUNK_BYTES-1))
#endif
#define SOURCE_KV_IDLE_CHUNKS 1U
struct source_kv_piece {struct mos_object_id id;u64 map;};
#define SOURCE_ATTN_INDICES 4096U
/* A Step's causal index lists cover Requests, not every prefill row.
 * A prefill row contributes a new query; its prior prefix appears once per
 * Request. Decode contributes one list per Request as well. */
#ifndef MOS_NATIVE_RUNTIME_ONLY
#define SOURCE_INDEX_CAPACITY ((u64)SOURCE_REQUESTS*SOURCE_SEQUENCE)
#define SOURCE_METADATA_BYTES (SOURCE_INDEX_CAPACITY*8+(u64)SOURCE_ROWS*128+65536+SOURCE_VLLM_METADATA)
#define SOURCE_ATTN_SPLITS (SOURCE_ATTN_INDICES+SOURCE_INDEX_CAPACITY*8)
#define SOURCE_ATTN_UNEVEN (SOURCE_ATTN_SPLITS+4096U)
#define SOURCE_INPUT_IDS (SOURCE_ATTN_UNEVEN+4096U)
#define SOURCE_INPUT_POSITIONS (SOURCE_INPUT_IDS+SOURCE_ROWS*8U)
#define SOURCE_INPUT_SLOTS (SOURCE_INPUT_POSITIONS+SOURCE_ROWS*8U)
#define SOURCE_INPUT_LENGTHS (SOURCE_INPUT_SLOTS+SOURCE_ROWS*8U)
#define SOURCE_INPUT_QO (SOURCE_INPUT_LENGTHS+SOURCE_ROWS*4U)
#define SOURCE_ATTN_BYTES (SOURCE_INPUT_QO+4096U)
/* Row tensors plus output/attention workspaces for the admitted Requests.
 * Page rounding covers the per-view alignment gaps and the counter page. */
#define SOURCE_HIDDEN_BYTES (MOS_NATIVE_HIDDEN*2U)
#define SOURCE_QUERY_BYTES (MOS_NATIVE_QUERY_HEADS*MOS_NATIVE_HEAD_DIM*2U)
#define SOURCE_QKV_BYTES ((MOS_NATIVE_QUERY_HEADS+2U*MOS_NATIVE_KV_HEADS)*MOS_NATIVE_HEAD_DIM*2U)
#define SOURCE_GATE_BYTES (MOS_NATIVE_INTERMEDIATE*4U)
#define SOURCE_ACTIVATION_BYTES (MOS_NATIVE_INTERMEDIATE*2U)
#define SOURCE_SCRATCH_BYTES ALIGN((u64)SOURCE_ROWS*(2*SOURCE_HIDDEN_BYTES+SOURCE_QKV_BYTES+SOURCE_QUERY_BYTES+SOURCE_GATE_BYTES+SOURCE_ACTIVATION_BYTES+MOS_NATIVE_HIDDEN*8*2)+(u64)SOURCE_REQUESTS*(MOS_NATIVE_QUERY_HEADS*8*MOS_NATIVE_HEAD_DIM*4+MOS_NATIVE_QUERY_HEADS*8*4+SOURCE_HIDDEN_BYTES+MOS_NATIVE_VOCAB*6)+SOURCE_ATTN_BYTES+65536+SOURCE_VLLM_SCRATCH,2ULL<<20)
#endif
struct source_object {struct mos_object_id id;u64 physical,bytes,va,map;u32 tier;bool allocated,mapped;
 struct mos_group_image group_image;struct mos_group group;struct mos_residency resident;};
struct source_qmd_template {u32 grid[3],block[3],shared,words[96];bool valid;};
struct source_program {struct source_object object;struct mos_native_prepared entry;u8 bank[2048];bool ready;u32 dynamic_shared;
    struct source_qmd_template qmd[8];unsigned next_qmd;};
/* Immutable producer descriptors belong to an Image, not to the device or
 * the current request. Keep this descriptor and its tables through unload. */
struct source_image {
    u64 bytes;
    bool directory_required; /* transport-only source; geometry arrives at activation */
    const struct mos_native_tensor_source *tensors;
    const struct mos_native_program_source *programs;
    u32 tensor_count,program_count,attention_maximum,program_family;
    u32 layer_count,hidden_size,intermediate_size,query_heads,kv_heads,head_dim,vocab_size,epsilon_bits,kv_slots;
    u32 sequence,output,batch,rows;
    u64 key;const char *name;
    bool captured_kv;
    const u8 *training_initial;
    u64 training_initial_bytes;
    const u8 *training_moments;
    u64 training_moment_bytes;
    u32 training_step;
    const struct mos_training_program *training_derivatives;
    u32 training_derivative_count;
    const struct mos_training_view *training_views;
    u32 training_view_count;
    u64 training_qkv_layer_bytes;
    struct mos_native_layer_tape training_layer_tape;
    const struct mos_training_initial_parameter *training_parameters;
    u32 training_parameter_count;
    const u32 *training_forward_ids;
    const u64 *training_forward_labels;
    /* The immutable Image chooses its source. Reader state/leases outlive
     * every Instance borrowing it; no default-disk fallback is permitted. */
    u32 disk_slot;
    bool disk_slot_valid;
    void *reader;
    int (*acquire)(void *,struct mos_object_id *,u64 *);
    int (*put)(void *);
    int (*release)(void *);
};
static int source_default_acquire(void *reader,struct mos_object_id *object,u64 *bytes) {
    return role_gpu_image_acquire(object,bytes);
}
static int source_default_put(void *reader) {return role_gpu_image_put();}
static int source_default_release(void *reader) {return role_gpu_image_release();}
/* An explicit immutable source slot is carried through the entire borrower
 * lifetime. No foreign descriptor uses the default Image's put/release. */
static int source_slot_acquire(void *reader,struct mos_object_id *object,u64 *bytes) {
    return role_image_source_acquire(*(const u32 *)reader,object,bytes);
}
static int source_slot_put(void *reader) {return role_image_source_put(*(const u32 *)reader);}
static int source_slot_release(void *reader) {return role_image_source_release(*(const u32 *)reader);}
static const struct source_image source_default_image={
#ifdef MOS_NATIVE_RUNTIME_ONLY
    .directory_required=true,
#else
    .bytes=MOS_NATIVE_IMAGE_BYTES,.tensors=native_tensor_sources,.programs=native_program_sources,
    .program_family=MOS_NATIVE_PROGRAM_FAMILY,
    .tensor_count=ARRAY_SIZE(native_tensor_sources),.program_count=ARRAY_SIZE(native_program_sources),
    .attention_maximum=MOS_NATIVE_ATTENTION_MAXIMUM,
    .layer_count=MOS_NATIVE_LAYERS,.hidden_size=MOS_NATIVE_HIDDEN,.intermediate_size=MOS_NATIVE_INTERMEDIATE,
    .query_heads=MOS_NATIVE_QUERY_HEADS,.kv_heads=MOS_NATIVE_KV_HEADS,.head_dim=MOS_NATIVE_HEAD_DIM,
    .vocab_size=MOS_NATIVE_VOCAB,.epsilon_bits=MOS_NATIVE_EPSILON_BITS,.kv_slots=MOS_NATIVE_KV_SLOTS,
    .sequence=MOS_NATIVE_MAX_SEQUENCE,.output=MOS_NATIVE_MAX_OUTPUT,.batch=MOS_NATIVE_BATCH,.rows=MOS_NATIVE_ROWS,
    .key=MOS_NATIVE_CATALOG_KEY,.name=MOS_NATIVE_MODEL_NAME,
#endif
    .acquire=source_default_acquire,.put=source_default_put,.release=source_default_release,
#if MOS_TRAINING_PARAMETERS
    .training_initial=mos_training_initial_weights,
    .training_initial_bytes=36700160ULL,
    .training_parameters=training_initial_parameters,.training_parameter_count=MOS_TRAINING_PARAMETERS,
    .training_step=MOS_TRAINING_RESTORE_STEP,
#endif
#if MOS_TRAINING_RESTORE_STEP
    .training_moments=mos_training_moments,.training_moment_bytes=73400320ULL,
#endif
#if MOS_TRAINING_FORWARD
    .training_forward_ids=training_forward_ids,.training_forward_labels=training_forward_labels,
#endif
#if MOS_TRAINING_PROGRAMS
    .training_derivatives=training_programs,.training_derivative_count=MOS_TRAINING_PROGRAMS,
#endif
#if MOS_TRAINING_VIEWS
    .training_views=training_views,.training_view_count=MOS_TRAINING_VIEWS,
    .training_qkv_layer_bytes=MOS_TRAINING_QKV_LAYER_BYTES,
    .training_layer_tape=MOS_TRAINING_LAYER_TAPE,
#endif
#ifdef MOS_CAPTURED_KV_SLOTS
    .captured_kv=true,
#endif
};
#include "native-layout.h"
/* Owner-generated CPU staging is reusable only for an identical complete
 * semantic launch descriptor and row order. GPU descriptors are overwritten
 * from this CPU input every Step; the hardware-owned copy is never read back. */
struct source_compute_cache {
    struct mos_native_forward forward;
    u32 last[SOURCE_REQUESTS],push[SOURCE_CACHE_WORDS];
    unsigned count,prefix_words,prefix_ops,prefix_release;
    unsigned words,frames,ops,release,chain_frame;
    u64 copy_bytes,acquires;
    bool valid,chainable,chain_system,profiled,local_bound;
};
/* All mutable model state is caller-owned. The device channel is still one
 * serialized lease; the emit callback carries this same Instance explicitly. */
struct source_instance {
    const struct source_image *input;
    const struct source_image *binding_input;
    struct source_layout layout;
    struct source_image runtime_image;
    struct source_object image_header,descriptor;
    struct mos_native_descriptor_read descriptor_read;
    u64 image_disk_bytes;
    bool image_header_read,descriptor_bound;
    u64 weight_file_offset,storage_owner;
    bool live,pending,image_held,image_release_pending,context,step_queued;
    bool image_streamed;void *image_reader;
    struct mos_native_image_read image_read;
    bool training_programs,training_loss_programs,training_head_program,training_norm_program,training_down_program,training_silu_program,training_gate_up_program;
    struct mos_training_job training_job;
    struct source_object training_objects[112][3];
    struct source_object training_scratch,training_readback;
    struct source_object training_tape,training_labels,training_gradient,training_loss_workspace,training_hidden_gradient,training_norm_inputs,training_norm_gradient,training_down_gradient,training_silu_gradient,training_gate_up_gradient;
    struct source_object training_derivatives[SOURCE_TRAINING_GROUPS],training_workspaces[SOURCE_TRAINING_GROUPS];
    struct mos_native_lora_tape tape;
    struct mos_native_lora lora;
    bool training_forward;
    bool retained,placement_queued;
    u32 placement_target;
    u64 placement_id,placement_begin,placement_at;u32 placement_phase,placement_cursor,placement_storage_phase;
    struct m3_owner_placement placement;
    struct mos_native_windows windows;
    struct mos_native_channel channel;
    struct mos_ce_transfer ce_move;
    /* Initial activation owns distinct command/release/staging lifetimes.
     * No residency Move may borrow this state or its pending tickets. */
    struct mos_ce_transfer ce_load;
    u32 load_phase,load_program,load_roles,load_chunk,load_release;
    int load_error;
    bool load_copy_active;
    u64 load_phase_at,load_weight_bytes,load_weight_at,load_copy_deadline;
    u64 load_table,load_assertion;
    u64 lease,next_va,ticket;
    u64 attention_metadata;
    u32 indices_used,indptr_used;
    u64 va_lease,va_base,va_bytes;
    struct source_object weights,kv,scratch,frames,frame_input,metadata,image,local,staging,layer_storage;
    u64 move_va,move_alias,move_ticket,move_bytes,move_started;
    u32 move_stage,move_index,move_tier,wanted_tier;
    struct mos_move_op move_op;struct mos_move_item move_item;
    struct mos_native_local local_storage;
    struct source_program program[SOURCE_PROGRAM_ROLES+2];
    struct mos_native_forward forward;
    struct mos_vllm8b_step_v1 vllm;
    struct mos_vllm8b_layer_v1 vllm_layers[36];
    struct mos_vllm8b_loaded_v2 vllm_bank[20];
    struct mos_vllm8b_sequence_v1 vllm_sequences[SOURCE_VLLM_GROUPS];
    u32 vllm_pages[SOURCE_VLLM_GROUPS][512];
    u32 vllm_prefill_tokens[2048]; /* private packed metadata input, disjoint from staging */
    u64 vllm_arena[2048],vllm_metadata,vllm_generation;
    struct mos_native_model_op vllm_op;
    bool vllm_bank_checked;
    struct source_vllm_plan_key vllm_plan;
    u64 vllm_plan_hits,vllm_plan_misses;

    unsigned frames_used,words,ops,quantum,count,chain_frame;
    bool chainable,chain_system,round_cpu_write,local_bound;
    bool frame_constants_ready,frame_upload_pending;
    struct source_compute_cache compiled;
    u32 release;
    u32 last[SOURCE_REQUESTS],owners[SOURCE_OWNERS],positions[SOURCE_OWNERS];
    struct source_object request_data[SOURCE_OWNERS];
    u32 *prompt[SOURCE_OWNERS],*slot[SOURCE_OWNERS];
    u32 credits[SOURCE_OWNERS],reserved_slots;
    struct mos_work work[SOURCE_REQUESTS];u32 ends[SOURCE_REQUESTS];
    struct source_kv_block kv_blocks[SOURCE_BLOCK_CAPACITY+1];
    u32 free_block,free_blocks;
    struct source_object kv_table;u32 kv_chunks,kv_chunk_used[SOURCE_CHUNK_CAPACITY];
    u32 prefix_owner,prefix_tokens;
    /* Optional decode-only v6 counters (warm preparation retained). CPU emit is nested in compose;
     * device time includes kernel, semaphore and memory stalls, not pure math.
     * [1]post-observed [2]steps [3]metadata [4]compose [5]emit [6]post [7]poll
     * [8]Move elapsed [9]Move bytes [10]kernels [11]DMA bytes [12]acquires
     * [13]valid device clocks [14]device elapsed [15]invalid device clocks. */
    u64 times[MOS_PROFILE_WORDS],posted_ns,gpu_start;
    bool profiling,profile_step,profile_timestamp;
    /* Kernel-time profiling (profile op 3 only; an ordinary reset leaves
     * every descriptor alone, so measured scenes never carry it): each kernel
     * QMD's release1 writes its completion GPU time (four-word semaphore)
     * after the frame staging's signal page. frame_role names each frame's
     * program; per-role totals are logged and cleared on each profile read. */
    bool kernel_times;
    u32 frame_role[SOURCE_FRAME_CAPACITY];
    u64 role_ns[SOURCE_PROGRAM_ROLES+1],role_launches[SOURCE_PROGRAM_ROLES+1];
    /* Adjacent completion intervals, separated by Request phase. Missing or
     * nonmonotonic stamps never make the following role inherit their gap. */
    u64 role_phase_ns[2][SOURCE_PROGRAM_ROLES+1];
    u64 role_phase_valid[2][SOURCE_PROGRAM_ROLES+1],role_phase_invalid[2][SOURCE_PROGRAM_ROLES+1];
};
enum source_placement_phase {SOURCE_PLACEMENT_SUBMIT,SOURCE_PLACEMENT_COPY,
    SOURCE_PLACEMENT_MAP,SOURCE_PLACEMENT_FENCE,SOURCE_PLACEMENT_READY};
/* Guest-clock wall intervals partition the lifecycle Op, including owner
 * progress gaps. COPY ends at the observed data semaphore; FENCE contains
 * the following verification submission, not a claim of GPU active time. */
static void source_placement_phase(struct source_instance *model,u32 phase) {
    if(!model->placement_queued)return;
    u64 now=role_now_ns();
    u32 base=model->placement_target?MOS_PROFILE_WAKE_SUBMIT_NS:MOS_PROFILE_PARK_SUBMIT_NS;
    model->times[base+model->placement_phase]+=now-model->placement_at;
    model->placement_at=now;model->placement_phase=phase;
}
/* The captured provider exposes one fixed KV bank set. This is a device
 * resource lease, not the mutable state of another model Instance. */
static struct source_instance *source_captured_owner;
static bool source_uses_captured_kv(const struct source_instance *model) {
    return model->input && model->input->captured_kv;
}
static const struct source_layout *source_layout_for(const struct source_instance *model) {
    return model->layout.valid?&model->layout:&source_bootstrap_layout;
}
static const struct source_image *source_image_for(const struct source_instance *model) {
    return model->input?model->input:&source_default_image;
}
static u32 source_kv_slots(const struct source_instance *model) {
#ifdef MOS_CAPTURED_KV_SLOTS
    if(source_uses_captured_kv(model))return MOS_CAPTURED_KV_SLOTS;
#endif
    return source_layout_for(model)->kv_slots;
}
static int source_kv_layer(struct source_instance *model,u32 layer,u64 *k,u64 *v) {
    if(!model->input || layer>=model->input->layer_count || !k || !v)return -EINVAL;
    if(source_uses_captured_kv(model)) {
#ifdef MOS_CAPTURED_KV_SLOTS
        if(source_captured_owner!=model)return -EBUSY;
        return mos_gpu_kv(layer,k,v);
#else
        return -EOPNOTSUPP;
#endif
    }
    u64 bytes=(u64)model->input->layer_count*2*source_layout_for(model)->kv_region;
    if(!model->kv.allocated || !model->kv.mapped || model->kv.bytes<bytes ||
       model->kv.va>~0ULL-bytes)return -EINVAL;
    struct mos_selection selected;int rc=mos_group_select(&model->kv.group,0,~0U,&selected);if(rc)return rc;
    if(selected.variant==MOS_SELECT_WAIT)return -EAGAIN;
    *k=selected.gpu+(u64)layer*2*source_layout_for(model)->kv_region;*v=*k+source_layout_for(model)->kv_region;
    return 0;
}
static int source_bind_image(struct source_instance *model,const struct source_image *input) {
    if(!input || !input->acquire || !input->put || !input->release)return -EINVAL;
    if(input->directory_required) {
        if(model->input)return model->binding_input==input?0:-EBUSY;
        if(input->captured_kv || input->training_parameter_count || input->training_derivative_count ||
           input->training_forward_ids || input->training_initial || input->training_moments)return -EOPNOTSUPP;
        model->binding_input=model->input=input;return 0;
    }
    if(input->bytes<4096 || !input->tensors || !input->tensor_count ||
       !input->programs || !input->program_count ||
       !input->attention_maximum || !input->acquire || !input->put || !input->release)return -EINVAL;
    if(input->training_derivative_count>ARRAY_SIZE(model->training_derivatives) ||
       (input->training_derivative_count && !input->training_derivatives))return -ENOSPC;
    /* A partially loaded or retained Instance keeps its original Image too. */
    if(model->input && model->input!=input) {
        /* A live v3 binding retains its original source identity while the
         * immutable tables come from its own lifetime-held directory. */
        return model->descriptor_bound && model->binding_input==input?0:-EBUSY;
    }
    struct source_layout layout;int layout_status=source_layout_derive(input,&layout);
    if(layout_status)return layout_status;
    if(input->captured_kv) {
#ifndef MOS_CAPTURED_KV_SLOTS
        return -EOPNOTSUPP;
#else
        /* Only this Image has a qualified provider in the current capture. */
        if(input!=&source_default_image)return -EOPNOTSUPP;
        if(source_captured_owner && source_captured_owner!=model)return -EBUSY;
        source_captured_owner=model;
#endif
    }
    if(!model->binding_input)model->binding_input=input;
    model->input=input;model->layout=layout;return 0;
}
static int source_retire_object(struct source_object *o);
/* Keep argmax/KV at their system-ordering role indices. The origin+entry
 * resolver, never a legacy name, binds every vLLM callback to these handles. */
static const char *const source_vllm_roles[SOURCE_PROGRAM_ROLES]={
    "vllm_embedding","vllm_rms0","vllm_wmma16","vllm_qk_rope","vllm_group_copy","vllm_kv",
    "vllm_fa_decode","vllm_fa_combine32","vllm_residual","vllm_silu","vllm_fa_combine8",
    "vllm_reset","vllm_argmax","vllm_cast","vllm_fa_prefill","vllm_tensor_qkv",
    "vllm_tensor_other","vllm_final","vllm_gemv64","vllm_gemv128"};
static const char *const source_roles[]={"embedding","rms_norm","gemm","qk_norm","rope","kv_store",
    "attention1","attention2","add_rms_norm","silu","splitk","metadata","argmax","cast","prefill_attention",
    "prefill_qkv_gemm","prefill_output_gemm","prefill_gate_up_gemm","prefill_down_gemm",
    "gemv","gemm_w32_k128","gemm_w32_k64","gemm_w16_stage1","gemm_t64_k32_s6",
    "gemm_t128x64_k64","gemm_t128x64_k32","gemm_t64x128_k64","gemm_t128x256_k32",
    "lora_add_q","lora_add_v","gemm_t64x256_k32","gemm_unsplit_output","gemm_unsplit_down","loss_partial","loss_reduce","loss_gradient","gemm_unsplit_qkv","gemm_unsplit_gate_up","head_gradient","final_norm_gradient","mlp_down_gradient","silu_gradient","gate_up_gradient","post_norm_gradient","attention_output_gradient"
#if MOS_TRAINING_EXTRA_ROLES
    ,MOS_TRAINING_EXTRA_ROLE_NAMES
#endif
};
static_assert(ARRAY_SIZE(source_roles)==SOURCE_PROGRAM_ROLES,"program role table capacity");
static const char *source_program_role(const struct source_instance *model,u32 index) {
    if(index>=SOURCE_PROGRAM_ROLES)return NULL;
    return source_image_for(model)->program_family?source_vllm_roles[index]:source_roles[index];
}
/* Training programs are one optional paired capability of the immutable
 * Image. A partial/duplicate pair fails before acquiring a GPU channel or
 * publishing any object. Ordinary serving Images still load28 roles. */
static int source_lora_programs(const struct source_image *input) {
    if(!input || !input->programs)return -EINVAL;
    unsigned q=0,v=0;
    for(unsigned i=0;i<input->program_count;i++) {
        const char *role=input->programs[i].role;if(!role)return -EINVAL;
        q+=!strcmp(role,"lora_add_q");v+=!strcmp(role,"lora_add_v");
    }
    if(!q && !v)return 0;
    return q==1 && v==1?1:-EINVAL;
}
/* Optional complete source-compiled loss capability, never a partial graph. */
static int source_loss_programs(const struct source_image *input) {
    if(!input || !input->programs)return -EINVAL;
    if(input->program_family)return 0;
    unsigned counts[3]={0};
    for(unsigned i=0;i<input->program_count;i++) {
        const char *role=input->programs[i].role;if(!role)return -EINVAL;
        for(unsigned j=0;j<3;j++)counts[j]+=!strcmp(role,source_roles[MOS_NATIVE_LOSS_PARTIAL_ROLE+j]);
    }
    if(!counts[0] && !counts[1] && !counts[2])return 0;
    return counts[0]==1 && counts[1]==1 && counts[2]==1 && input->training_forward_ids &&
        input->training_forward_labels && source_lora_programs(input)==1?1:-EINVAL;
}
static_assert(MOS_NATIVE_LOSS_PARTIAL_ROLE==33 && MOS_NATIVE_LOSS_GRADIENT_ROLE==35,"loss role ABI");
static u64 source_training_tape_bytes(const struct source_instance *model) {
    return MOS_TRAINING_TAPE_BYTES+ARRAY_SIZE(model->lora.layers)*(model->input->training_qkv_layer_bytes+model->input->training_layer_tape.layer_bytes);
}
static u64 source_training_receipt_bytes(const struct source_instance *model) {
    if(model->input->training_derivative_count || model->input->training_view_count) {
        u64 bytes=MOS_TRAINING_GATE_UP_RECEIPT_BYTES;
        for(unsigned i=0;i<model->input->training_derivative_count;i++)bytes+=model->input->training_derivatives[i].output_bytes;
        for(unsigned i=0;i<model->input->training_view_count;i++)bytes+=model->input->training_views[i].bytes;
        return bytes;
    }
    if(model->training_gate_up_program)return MOS_TRAINING_GATE_UP_RECEIPT_BYTES;
    if(model->training_silu_program)return MOS_TRAINING_SILU_RECEIPT_BYTES;
    if(model->training_down_program)return MOS_TRAINING_DOWN_RECEIPT_BYTES;
    if(model->training_norm_program)return MOS_TRAINING_FINAL_NORM_RECEIPT_BYTES;
    if(model->training_head_program)return MOS_TRAINING_NORM_RECEIPT_BYTES;
    return model->training_loss_programs?MOS_TRAINING_LOSS_RECEIPT_BYTES:MOS_TRAINING_RECEIPT_BYTES;
}
static int source_training_retire_aux(struct source_instance *model) {
    struct source_object *objects[]={&model->training_tape,&model->training_gradient,
        &model->training_loss_workspace,&model->training_labels,&model->training_hidden_gradient,&model->training_norm_inputs,&model->training_norm_gradient,&model->training_down_gradient,&model->training_silu_gradient,&model->training_gate_up_gradient};
    for(unsigned i=0;i<ARRAY_SIZE(objects);i++){int rc=source_retire_object(objects[i]);if(rc)return rc;}
    for(unsigned i=0;i<model->input->training_derivative_count;i++) {
        int rc=source_retire_object(&model->training_derivatives[i]);if(rc)return rc;
        rc=source_retire_object(&model->training_workspaces[i]);if(rc)return rc;
    }
    return 0;
}
static int source_wait_map(u64 ticket) {
    u64 end=role_now_ns()+5ULL*1000000000;
    for (;;) {int rc=mos_role_gpu_poll(ticket);if(rc<0)return rc;if(rc==1)return 0;
        if(role_now_ns()>=end)return -ETIMEDOUT;role_pause();}
}
static void source_residency_publish(struct source_object *o) {
 o->resident=(struct mos_residency){.flags=o->tier?MOS_MEMORY_GPU:MOS_MEMORY_RAM,
  .slot=-1,.gpu_va=o->tier?o->va:0,.ram_gpu_va=o->tier?0:o->va,.bytes=o->bytes,
  .cpu=o->tier?0:(u64)(unsigned long)role_va(o->physical),.epoch=o->resident.epoch+1};
}
static int source_map_post(struct source_instance *model,struct source_object *o,u64 va) {
    if(!model->va_lease || o->mapped || o->bytes&4095 || o->physical&4095 ||
       va<model->va_base || va-model->va_base>model->va_bytes ||
       o->bytes>model->va_bytes-(va-model->va_base) ||
       va>model->move_va || o->bytes>model->move_va-va)return -EINVAL;
    int rc=mos_role_gpu_map(o->id,va,&o->map);if(rc) {
        m3_gpu_map_error(va,o->physical,o->bytes,o->tier,rc);
        u64 stats[15],objects=mos_role_object_stats(stats);
        struct m3_image_domain domain;u64 existing=0;u32 existing_tier=0;
        int translated=m3_gpu_image_domain(&domain);
        if(!translated)translated=m3_gpu_translate(domain.root,domain.tier,va,&existing,&existing_tier);
        pr_err("M5_NATIVE_OBJECT_MAP_FAIL bytes=%llu tier=%u physical=%llx va=%llx status=%d objects=%llu vram_program_bytes=%llu translation_status=%d existing_physical=%llx existing_tier=%u\n",
            o->bytes,o->tier,o->physical,va,rc,objects,stats[9],translated,existing,existing_tier);return rc;
    }
    o->mapped=true;o->va=va;return 0;
}
static int source_map_publish(struct source_instance *model,struct source_object *o) {

 o->group_image=(struct mos_group_image){.rows=1,.members=1,.stride=o->bytes,
  .variants=MOS_VARIANT(MOS_SELECT_GPU)|MOS_VARIANT(MOS_SELECT_PCIE)};
 int rc=mos_group_bind(&o->group,&o->group_image,&o->resident,sizeof(o->resident),0);if(rc)return rc;
 source_residency_publish(o);
    if(o==&model->weights || o==&model->frames) {
        int granule=mos_role_gpu_mapping_granule(o->map);if(granule<0)return granule;
        pr_info("M5_NATIVE_OBJECT_MAP object=%s bytes=%llu granule=%d stable_va=%llx\n",
            o==&model->weights?"weights":"frames",o->bytes,granule,o->va);
    }
    return 0;
}
static int source_map(struct source_instance *model,struct source_object *o,u64 va) {
    int rc=source_map_post(model,o,va);if(rc)return rc;
    rc=source_wait_map(o->map);return rc?rc:source_map_publish(model,o);
}
/* An unloaded native model keeps its VRAM Objects as its budget (quote 186):
 * another model cannot take them, and its next load takes them back in
 * place, so the activation fits exactly where it ran before. */
static struct {struct mos_object_id id;u64 bytes;bool held;} source_held[96];
static struct {u64 ticket,base,bytes;} source_held_va;
static int source_hold_object(struct source_object *o) {
    if(o->mapped) {int rc=mos_role_gpu_unmap(o->map);if(rc)return rc;
        rc=source_wait_map(o->map);if(rc)return rc;o->mapped=false;}
    if(o->allocated && o->tier)
        for(unsigned i=0;i<ARRAY_SIZE(source_held);i++)if(!source_held[i].held) {
            source_held[i].id=o->id;source_held[i].bytes=o->bytes;source_held[i].held=true;
            o->allocated=false;return 0;
        }
    if(o->allocated) {int rc=mos_role_object_free(o->id);if(rc)return rc;o->allocated=false;}
    return 0;
}
/* A model that activates may take back what an unloaded model holds: the
 * hold keeps a resident model's growth out, not another model's admission. */
__attribute__((used,retain,visibility("default")))
int mos_native_release_held(void) {
    for(unsigned i=0;i<ARRAY_SIZE(source_held);i++)if(source_held[i].held) {
        int rc=mos_role_object_free(source_held[i].id);if(rc)return rc;source_held[i].held=false;
    }
    if(source_held_va.ticket) {
        int rc=mos_role_gpu_va_release(source_held_va.ticket);if(rc)return rc;source_held_va.ticket=0;
    }
    return 0;
}
static bool source_take_held(struct mos_object_id *id,u64 bytes) {
    for(unsigned i=0;i<ARRAY_SIZE(source_held);i++)
        if(source_held[i].held && source_held[i].bytes==bytes){*id=source_held[i].id;source_held[i].held=false;return true;}
    return false;
}
static int source_backing(struct source_instance *model,struct source_object *o,u32 tier,u32 kind,u64 bytes) {
    if(o->allocated || !bytes || bytes>~0ULL-4095)return -EINVAL;
    u64 alignment=bytes>=2ULL<<20?2ULL<<20:4096;
    if(bytes>~0ULL-(alignment-1))return -EINVAL;
    bytes=ALIGN(bytes,alignment);
    int rc=tier&&source_take_held(&o->id,bytes)?0:
        tier?mos_role_vram_alloc(kind,bytes,alignment,&o->id):mos_role_ram_alloc(kind,bytes,alignment,&o->id);
    if(rc) {
        u64 stats[15],objects=mos_role_object_stats(stats);
        pr_err("M5_NATIVE_OBJECT_ALLOC_FAIL bytes=%llu alignment=%llu tier=%u kind=%u status=%d objects=%llu vram_program_bytes=%llu free_vram=%llu largest_vram=%llu\n",
            bytes,alignment,tier,kind,rc,objects,stats[9],mos_role_memory_free_vram_bytes(),mos_role_memory_largest_vram_bytes(alignment));return rc;
    }o->allocated=true;
    rc=mos_role_object_location(o->id,&o->physical,&o->bytes,&o->tier);if(rc)return rc;
    if(o->tier!=tier || o->bytes<bytes)return -EINVAL;
    if(tier && (o->physical<model->placement.vram ||
       o->physical-model->placement.vram>model->placement.vram_bytes ||
       o->bytes>model->placement.vram_bytes-(o->physical-model->placement.vram)))return -EINVAL;
    return 0;
}
static int source_alloc(struct source_instance *model,struct source_object *o,u32 tier,u32 kind,u64 bytes) {
    u64 alignment=bytes>=2ULL<<20?2ULL<<20:4096;
    int rc=source_backing(model,o,tier,kind,bytes);if(rc)return rc;
    model->next_va=ALIGN(model->next_va,alignment);
    rc=source_map(model,o,model->next_va);if(rc)return rc;
    model->next_va+=o->bytes;
    if(!tier)memset(role_va(o->physical),0,o->bytes);
    return 0;
}
/* The serving stream covers the Image's actual layer count. A LoRA Image
 * admits its derivative launches in the same private staging before any
 * GPU publication. Command capacity covers each staged Op's wire extent. */
static unsigned source_stream_frames(const struct source_instance *model) {
    unsigned frames=model->training_programs?SOURCE_TRAINING_FRAMES:source_layout_for(model)->frames;
    if(model->input)for(unsigned i=0;i<model->input->training_derivative_count;i++)frames+=model->input->training_derivatives[i].launch_count;
    return frames;
}
static unsigned source_stream_commands(const struct source_instance *model) {
    unsigned bytes=source_layout_for(model)->frames*30U*sizeof(u32);
    if(model->training_programs)bytes*=2;
    /* source_emit reserves at most30 command words for each additional Op. */
    if(model->input)for(unsigned i=0;i<model->input->training_derivative_count;i++)bytes+=model->input->training_derivatives[i].launch_count*30U*sizeof(u32);
    return bytes;
}
/* CB0 is immutable across an identical prepared Step. QMDs are hardware
 * owned after submission and must always be restored from CPU input. Keep
 * these sections contiguous in the same allocation so reuse uploads only
 * QMDs, without new mappings, objects or a different native serving path. */
static u8 *source_frame(struct source_instance *model,unsigned index) {return role_va(model->frame_input.physical+(u64)index*SOURCE_CONSTANT_BYTES);}
static u64 source_qmd_offset(struct source_instance *model,unsigned index) {return (u64)source_stream_frames(model)*SOURCE_CONSTANT_BYTES+(u64)index*SOURCE_QMD_BYTES;}
static u32 *source_frame_qmd(struct source_instance *model,unsigned index) {return role_va(model->frame_input.physical+source_qmd_offset(model,index));}
static u32 *source_commands(struct source_instance *model) {return role_va(model->frame_input.physical+(u64)source_stream_frames(model)*SOURCE_FRAME_BYTES);}
static u64 source_signal_va(struct source_instance *model) {return model->frame_input.va+(u64)source_stream_frames(model)*SOURCE_FRAME_BYTES+source_stream_commands(model);}
static u32 *source_signal(struct source_instance *model) {return role_va(model->frame_input.physical+(u64)source_stream_frames(model)*SOURCE_FRAME_BYTES+source_stream_commands(model));}
/* Kernel completion stamps, 16 bytes per frame, the page after the signal. */
static u64 source_stamp_va(struct source_instance *model) {return source_signal_va(model)+4096;}
static u8 *source_stamps(struct source_instance *model) {return (u8 *)source_signal(model)+4096;}
/* Profile resets invalidate counted preparation; all elapsed fields use the
 * shared counter path and the Step's existing final completion timestamp. */
static void source_profile_control(struct source_instance *model,u32 op) {
    if(op<=1 || op==3)model->compiled.valid=false;
    else {
        if(model->vllm_plan_hits || model->vllm_plan_misses)
            pr_info("ROLE_NATIVE_PLAN family=vllm8b prepared_hits=%llu prepared_misses=%llu boundary=cpu_decode_preparation\n",
                model->vllm_plan_hits,model->vllm_plan_misses);
        for(unsigned r=0;r<ARRAY_SIZE(model->role_ns);r++) if(model->role_launches[r])
            pr_info("ROLE_NATIVE_KERNEL role=%s launches=%llu ns=%llu\n",
                source_program_role(model,r)?source_program_role(model,r):"other",model->role_launches[r],model->role_ns[r]);
        for(unsigned p=0;p<2;p++)for(unsigned r=0;r<ARRAY_SIZE(model->role_ns);r++)
            if(model->role_phase_valid[p][r] || model->role_phase_invalid[p][r])
                pr_info("ROLE_NATIVE_KERNEL_PHASE phase=%s role=%s valid=%llu invalid=%llu ns=%llu boundary=preceding_completion\n",
                    p?"decode":"prefill",source_program_role(model,r)?source_program_role(model,r):"other",
                    model->role_phase_valid[p][r],model->role_phase_invalid[p][r],model->role_phase_ns[p][r]);
    }
    memset(model->role_ns,0,sizeof(model->role_ns));memset(model->role_launches,0,sizeof(model->role_launches));
    model->vllm_plan_hits=model->vllm_plan_misses=0;
    memset(model->role_phase_ns,0,sizeof(model->role_phase_ns));
    memset(model->role_phase_valid,0,sizeof(model->role_phase_valid));
    memset(model->role_phase_invalid,0,sizeof(model->role_phase_invalid));
}
/* Charge each kernel the GPU time from the previous completion (the Step's
 * post for the first) to its own, so launch gaps go to the later kernel.
 * The native Step's kernels run one after another in frame order. */
static void source_kernel_times(struct source_instance *model) {
    const u8 *stamps=source_stamps(model);u64 last=model->gpu_start,previous=last;
    unsigned phase=model->forward.phase?1:0;
    for(unsigned f=0;f<model->frames_used && f<ARRAY_SIZE(model->frame_role);f++) {
        u64 at=*(const volatile u64 *)(stamps+(u64)f*16+8);unsigned role=model->frame_role[f];
        if(role<ARRAY_SIZE(model->role_ns)) {
            if(previous && at>last) {
                model->role_phase_ns[phase][role]+=at-previous;model->role_phase_valid[phase][role]++;
            } else model->role_phase_invalid[phase][role]++;
        }
        previous=at>last?at:0;
        if(!at || role>=ARRAY_SIZE(model->role_ns))continue;
        model->role_launches[role]++;
        if(last && at>last)model->role_ns[role]+=at-last;
        if(at>last)last=at;
    }
}
static int source_reset_stream(struct source_instance *model) {
    if(model->pending)return -EBUSY;
    model->frames_used=model->words=model->ops=model->release=0;
    model->chainable=model->round_cpu_write=model->frame_upload_pending=model->local_bound=false;return 0;
}
/* Entry resources/programs/nonzero constant banks are immutable per loaded
 * Instance. Cache only kernel geometry, not arguments or a Step graph.
 * Every hit rebinds into fresh CPU staging before upload; hardware-owned
 * descriptors and their dependent/profiling mutations never enter this cache. */
static int source_qmd(struct source_program *program,const struct mos_native_launch *l,u32 *qmd,u8 *bank) {
    for(unsigned i=0;i<ARRAY_SIZE(program->qmd);i++) {
        const struct source_qmd_template *t=&program->qmd[i];
        if(t->valid && t->shared==l->shared_bytes && !memcmp(t->grid,l->grid,sizeof(t->grid)) &&
           !memcmp(t->block,l->block,sizeof(t->block)))
            return mos_native_qmd_reuse(t->words,l->constants[0].address,l->release_value,qmd,bank,2048);
    }
    int rc=mos_native_qmd(l,qmd,bank,2048);if(rc)return rc;
    struct source_qmd_template *t=&program->qmd[program->next_qmd++%ARRAY_SIZE(program->qmd)];
    memcpy(t->grid,l->grid,sizeof(t->grid));memcpy(t->block,l->block,sizeof(t->block));
    t->shared=l->shared_bytes;memcpy(t->words,qmd,sizeof(t->words));t->valid=true;return 0;
}
static int source_emit_inner(struct source_instance *model,const struct mos_native_model_op *op) {
    if(op->kind==2) {
        u64 va=op->destination;
        if(model->pending || !model->metadata.mapped || !op->copy_bytes ||
           op->copy_bytes>sizeof(op->parameters) || va&3 || va<model->metadata.va ||
           va-model->metadata.va>model->metadata.bytes ||
           op->copy_bytes>model->metadata.bytes-(va-model->metadata.va))return -EINVAL;
        model->compiled.valid=false;model->round_cpu_write=true;
        memcpy(role_va(model->metadata.physical+va-model->metadata.va),op->parameters,op->copy_bytes);
        return 0;
    }
    u32 *push=source_commands(model);unsigned cursor=model->words;
    if(model->ops>=source_stream_frames(model) || cursor+30>source_stream_commands(model)/4)return -ENOSPC;
    bool bind_local=op->kind==0 && op->role<SOURCE_PROGRAM_ROLES &&
        model->program[op->role].entry.local_bytes && !model->local_bound;
    bool chain=op->kind==0 && model->chainable && model->frames_used &&
        op->role<SOURCE_PROGRAM_ROLES && !bind_local;
    if(model->ops && !chain) {
        int rc=mos_native_acquire_pushbuffer(source_signal_va(model),model->release,push+cursor);
        if(rc)return rc;cursor+=6;
    }
    if(model->release==~0U)return -EOVERFLOW;
    u32 release=model->release+1;int rc;
    if(op->kind==1) {
        struct mos_native_dma d={op->source,op->destination,source_signal_va(model),op->copy_bytes,release};
        rc=mos_native_dma_pushbuffer(&d,push+cursor);if(rc)return rc;cursor+=17;
        model->chainable=false;
    } else if(op->kind==0) {
        if(op->role>=SOURCE_PROGRAM_ROLES || model->frames_used==source_stream_frames(model))return -EINVAL;
        struct source_program *program=&model->program[op->role];
        if(!program->ready || op->parameter_bytes!=program->entry.parameter_bytes ||
           program->entry.constant0_bytes>2048)return -EINVAL;
        unsigned frame=model->frames_used;
        u8 *bank=source_frame(model,frame);u64 bank_va=model->frames.va+(u64)frame*SOURCE_CONSTANT_BYTES;
        u32 *qmd=source_frame_qmd(model,frame);u64 qmd_va=model->frames.va+source_qmd_offset(model,frame);
        model->compiled.valid=false;model->frame_constants_ready=false; /* Fresh bindings require a full upload. */
        memcpy(bank,program->bank,program->entry.constant0_bytes);
        struct mos_native_prepared p;
        rc=mos_native_rebind(&program->entry,bank_va,bank,2048,op->parameters,op->parameter_bytes,&model->windows,&p);
        if(rc)return rc;
        struct mos_native_launch l={.program=p.program,.code_bytes=p.code_bytes,.registers=p.registers,
            .shared_bytes=max_t(u32,1024,p.shared_section_bytes)+max_t(u32,op->shared,program->dynamic_shared),.local_bytes=p.local_bytes,
            .release_address=source_signal_va(model),.release_value=release};
        memcpy(l.constants,p.constants,sizeof(l.constants));memcpy(l.grid,op->grid,sizeof(l.grid));memcpy(l.block,op->block,sizeof(l.block));
        if(l.local_bytes) {
            if(!model->local.allocated || !model->local.mapped)return -EINVAL;
            rc=mos_native_qmd_with_local(&l,&model->local_storage,qmd,bank,2048);if(rc)return rc;
            /* The one arena stays pinned through this Step's final release.
             * Rebind only on its first use, after the preceding root wait.
             * Later dependent QMDs keep that same per-channel binding. */
            if(bind_local) {
                push[cursor++]=0x20012000;push[cursor++]=0xcec0;
                rc=mos_native_local_pushbuffer(&model->local_storage,push+cursor);if(rc)return rc;cursor+=7;
                model->local_bound=true;
            }
        } else {rc=source_qmd(program,&l,qmd,bank);if(rc)return rc;}
        if(model->profile_step && model->kernel_times && frame<ARRAY_SIZE(model->frame_role)) {
            /* clcec0qmd.h QMDv5 release1: enable, FOUR_WORDS (payload and GPU
             * time), no membar; address words 24-25, payload word 26. Every
             * change of profile mode drops the compute cache, so stamped and
             * plain Steps never share cached descriptors. */
            u64 at=source_stamp_va(model)+(u64)frame*16;
            qmd[9]=(qmd[9]&0xffffU)|(1U<<16);
            qmd[24]=(u32)at;qmd[25]=(u32)(at>>32)&0x1ffffffU;qmd[26]=frame+1;qmd[27]=0;
            model->frame_role[frame]=op->role;
        }
        if(chain) {
            /* Completion schedules the adjacent consumer directly. The last
             * QMD still publishes the SYS release before any copy/CPU user.
             * First local-arena binds and copies retain explicit root waits. */
            rc=mos_native_chain_qmd(source_frame_qmd(model,model->chain_frame),
                qmd_va,qmd,model->chain_system);
            if(rc)return rc;
        } else {
            rc=mos_native_pushbuffer_with_windows(qmd_va,&model->windows,push+cursor);if(rc)return rc;
            cursor+=14;
        }
        /* Split metadata now writes GPU scratch; argmax still writes owner
         * RAM and private KV may be parked there too. Roots/copy boundaries
         * retain their original system ordering. */
        model->chain_system=op->role==MOS_NATIVE_ARGMAX_ROLE ||
            (op->role==MOS_NATIVE_KV_ROLE && model->kv.allocated && !model->kv.tier);
        model->chain_frame=frame;model->chainable=true;model->frames_used++;
    } else return -EINVAL;
    model->words=cursor;model->ops++;model->release=release;return 0;
}
static int source_emit(void *,const struct mos_native_model_op *);
static int source_emit(void *context,const struct mos_native_model_op *op) {
    struct source_instance *model=context;
    if(!model)return -EINVAL;
    u64 begin=model->profile_step?role_now_ns():0;
    unsigned before=model->ops,before_words=model->words;
    int rc=source_emit_inner(model,op);
    if(rc)pr_err("MODEL_OP_ERROR kind=%u role=%u status=%d ops=%u frames=%u words=%u frame_capacity=%u command_bytes=%u\n",
        op->kind,op->role,rc,model->ops,model->frames_used,model->words,source_stream_frames(model),source_stream_commands(model));
    if(begin) {
        model->times[MOS_PROFILE_EMIT_NS]+=role_now_ns()-begin;
        if(!rc) {
            if(op->kind==0)model->times[MOS_PROFILE_KERNELS]++;
            if(op->kind==1)model->times[MOS_PROFILE_DMA_BYTES]+=op->copy_bytes;
            if(op->kind!=2 && before && model->words!=before_words)model->times[MOS_PROFILE_ACQUIRES]++;
        }
    }
    return rc;
}
/* CPU builds in coherent RAM; GPU QMD/constant reads use cached VID.
 * Fresh bindings upload both sections. An identical prepared Step retains
 * read-only GPU CB0 and restores only the hardware-mutated QMD section.
 * Actual completion must have qualified the preceding full upload. One
 * leading copy/acquire still orders fresh QMDs before every launch.
 * MAX is outside the bounded per-round release sequence and differs from the
 * zero that channel.post writes before publication. It cannot be a stale match. */
static int source_upload_frames(struct source_instance *model) {
    if(!model->frames_used)return 0;
    if(model->input && model->input->program_family) {
    /* Constants and QMDs occupy separate capacity-sized sections. Upload only
     * their live prefixes: the gap between them is not part of this Program.
     * The first copy cannot satisfy the final acquire, even if it completes
     * while the second copy is still reading its retained RAM source. */
    bool constants=!(model->compiled.valid && model->frame_constants_ready);
    u64 qmd=source_qmd_offset(model,0);
    u64 qmd_bytes=(u64)model->frames_used*SOURCE_QMD_BYTES;
    u64 constant_bytes=constants?(u64)model->frames_used*SOURCE_CONSTANT_BYTES:0;
    unsigned prefix_words=23+(constants?17:0),capacity=source_stream_commands(model)/4;
    if(model->pending || model->frames_used>source_stream_frames(model) ||
       !model->frames.mapped || !model->frame_input.mapped ||
       qmd+qmd_bytes>model->frames.bytes || qmd+qmd_bytes>model->frame_input.bytes ||
       !model->ops || model->release==~0U || capacity<prefix_words ||
       model->words>capacity-prefix_words)return -EINVAL;
    u32 prefix[40];unsigned used=0;int rc;
    if(constants) {
        struct mos_native_dma cb={model->frame_input.va,model->frames.va,
            source_signal_va(model),constant_bytes,~0U-1};
        rc=mos_native_dma_pushbuffer(&cb,prefix);if(rc)return rc;used=17;
    }
    struct mos_native_dma descriptors={model->frame_input.va+qmd,model->frames.va+qmd,
        source_signal_va(model),qmd_bytes,~0U};
    rc=mos_native_dma_pushbuffer(&descriptors,prefix+used);if(rc)return rc;used+=17;
    rc=mos_native_acquire_pushbuffer(source_signal_va(model),~0U,prefix+used);if(rc)return rc;
    used+=6;
    u32 *push=source_commands(model);
    memmove(push+used,push,model->words*4);memcpy(push,prefix,used*4);
    model->words+=used;model->ops++;model->frame_upload_pending=true;
    if(model->profile_step) {
        model->times[MOS_PROFILE_DMA_BYTES]+=constant_bytes+qmd_bytes;
        model->times[MOS_PROFILE_ACQUIRES]++;
    }
    return 0;
    }
    u64 offset=model->compiled.valid && model->frame_constants_ready?source_qmd_offset(model,0):0;
    u64 end=source_qmd_offset(model,model->frames_used),bytes=end-offset;
    if(model->pending || model->frames_used>source_stream_frames(model) ||
       !model->frames.mapped || !model->frame_input.mapped ||
       end>model->frames.bytes || end>model->frame_input.bytes ||
       !model->ops || model->release==~0U ||
       model->words>source_stream_commands(model)/4-23)return -EINVAL;
    u32 prefix[23];
    struct mos_native_dma copy={model->frame_input.va+offset,model->frames.va+offset,
        source_signal_va(model),bytes,~0U};
    int rc=mos_native_dma_pushbuffer(&copy,prefix);if(rc)return rc;
    rc=mos_native_acquire_pushbuffer(source_signal_va(model),~0U,prefix+17);if(rc)return rc;
    u32 *push=source_commands(model);
    memmove(push+23,push,model->words*4);
    memcpy(push,prefix,sizeof(prefix));
    model->words+=23;model->ops++;model->frame_upload_pending=true;
    if(model->profile_step){model->times[MOS_PROFILE_DMA_BYTES]+=bytes;model->times[MOS_PROFILE_ACQUIRES]++;}
    return 0;
}
static int source_post(struct source_instance *model) {
    if(!model->ops || model->pending)return -EINVAL;
    u64 begin=model->profile_step?role_now_ns():0;
    if(begin) {
        source_signal(model)[2]=source_signal(model)[3]=0;
        if(model->kernel_times)memset(source_stamps(model),0,(u64)model->frames_used*16);
        model->posted_ns=begin;
        model->gpu_start=mos_gpu_clock();
    }
    wmb();
    int rc=mos_native_post(&model->channel,model->frame_input.va+(u64)source_stream_frames(model)*SOURCE_FRAME_BYTES,
        model->words,source_signal(model),model->release,&model->ticket);
    if(begin)model->times[MOS_PROFILE_SUBMIT_NS]+=role_now_ns()-begin;
    if(!rc)model->pending=true;return rc;
}
static int source_poll_stream(struct source_instance *model) {
    if(!model->pending)return -EINVAL;
    u64 begin=model->profile_step?role_now_ns():0;
    int rc=mos_native_poll(&model->channel,model->ticket);
    if(begin)model->times[MOS_PROFILE_POLL_NS]+=role_now_ns()-begin;
    if(rc==1) {
        model->pending=false;
        if(model->frame_upload_pending)model->frame_constants_ready=true;
        model->frame_upload_pending=false;
    }
    return rc;
}
static int source_copy_chunk(struct source_instance *model,u64 from,u64 to,u32 bytes) {
    int rc=source_reset_stream(model);if(rc)return rc;
    struct mos_native_model_op op={.kind=1,.source=from,.destination=to,.copy_bytes=bytes};
    rc=source_emit(model,&op);if(rc)return rc;rc=source_post(model);if(rc)return rc;
    u64 end=role_now_ns()+10ULL*1000000000;
    while((rc=source_poll_stream(model))==0) {if(role_now_ns()>=end)return -ETIMEDOUT;role_pause();}
    return rc==1?0:rc;
}
/* The copy-engine Op carries a u32 length, while an Image can exceed4GiB.
 * Each chunk retains the same mapped objects until its completion fence. */
static int source_copy_sync(struct source_instance *model,u64 from,u64 to,u64 bytes) {
    while(bytes) {
        u32 count=min_t(u64,bytes,1ULL<<30);
        int rc=source_copy_chunk(model,from,to,count);if(rc)return rc;
        from+=count;to+=count;bytes-=count;
    }
    return 0;
}
/* Hot per-token inputs, attention indices and GPU-generated split metadata
 * stay in existing cached scratch. CPU keeps the causal staging records and
 * uploads only live extents once per Step instead of per-layer RAM reads.
 * Uploads precede forward kernels through the same real stream dependencies.
 * No extra object or serving path; scratch moves only while fully drained. */
static int source_attention_forward(struct source_instance *model,struct mos_native_forward *f) {
    if(!model->attention_metadata || !model->scratch.mapped || !model->scratch.tier ||
       model->attention_metadata<model->scratch.va ||
       model->attention_metadata-model->scratch.va>model->scratch.bytes ||
       source_layout_for(model)->attn_bytes>model->scratch.bytes-(model->attention_metadata-model->scratch.va) ||
       !model->count || model->count>SOURCE_REQUESTS || !model->forward.rows || model->forward.rows>source_layout_for(model)->rows ||
       model->indices_used>source_layout_for(model)->index_capacity)return -EINVAL;
    *f=model->forward;
    /* Bind a read-only view of final normalized rows when the current Request
     * order is contiguous. Hidden scratch stays leased through the final
     * projection/release; the canonical selection buffer remains available
     * for strided prefill. No data is overwritten or copied for this view. */
    bool contiguous=f->hidden && model->last[0]<f->rows;
    for(unsigned i=1;i<model->count;i++)
        if(model->last[i]!=model->last[0]+i || model->last[i]>=f->rows)contiguous=false;
    if(contiguous)f->selected=f->hidden+(u64)model->last[0]*model->input->hidden_size*2;
    f->indptr=model->attention_metadata;
    f->indices=model->attention_metadata+SOURCE_ATTN_INDICES;
    f->splits=model->attention_metadata+source_layout_for(model)->attn_splits;
    f->uneven=model->attention_metadata+source_layout_for(model)->attn_uneven;
    struct mos_native_model_op copy={.kind=1,.source=model->forward.indptr,
        .destination=f->indptr,.copy_bytes=model->indptr_used*4};
    int rc=source_emit(model,&copy);if(rc)return rc;
    if(model->indices_used) {
        copy.source=model->forward.indices;copy.destination=f->indices;copy.copy_bytes=model->indices_used*8;
        rc=source_emit(model,&copy);if(rc)return rc;
    }
    /* Bind the same kernel parameters to cached copies of all recurring
     * CPU inputs. Outputs consumed by CPU (tokens) and counter-zero staging
     * remain in owner RAM and keep their real system-visible fences. */
    const u64 source[]={f->ids,f->positions,f->slots,f->lengths,f->qo};
    const u32 offset[]={source_layout_for(model)->input_ids,source_layout_for(model)->input_positions,source_layout_for(model)->input_slots,source_layout_for(model)->input_lengths,source_layout_for(model)->input_qo};
    const u32 bytes[]={f->rows*8,f->rows*8,f->rows*8,f->rows*4,(model->count+1)*8};
    u64 *destination[]={&f->ids,&f->positions,&f->slots,&f->lengths,&f->qo};
    for(unsigned i=0;i<ARRAY_SIZE(source);i++) {
        if(source[i]<model->metadata.va || source[i]-model->metadata.va>model->metadata.bytes ||
           bytes[i]>model->metadata.bytes-(source[i]-model->metadata.va))return -EINVAL;
        *destination[i]=model->attention_metadata+offset[i];
        copy.source=source[i];copy.destination=*destination[i];copy.copy_bytes=bytes[i];
        rc=source_emit(model,&copy);if(rc)return rc;
    }
    return 0;
}
/* Metadata copies are composed before this lookup on every Step. Their byte
 * lengths may change as causal prefixes grow. Only the following compute
 * stream and CPU CB/QMD staging are retained; prefix commands remain fresh.
 * Profiled Steps retain the real warm path, with cached compute Ops counted
 * on every replay after the first counted preparation. */
static bool source_compute_cache_reuse(struct source_instance *model,const struct mos_native_forward *f) {
    const struct source_compute_cache *c=&model->compiled;
    if(model->training_programs || model->pending || model->round_cpu_write || !c->valid ||
       (model->profile_step && !c->profiled) ||
       !model->count || model->count>SOURCE_REQUESTS || c->count!=model->count ||
       c->prefix_words!=model->words || c->prefix_ops!=model->ops || c->prefix_release!=model->release ||
       c->words>ARRAY_SIZE(c->push) || model->words>source_stream_commands(model)/4 ||
       c->words>source_stream_commands(model)/4-model->words ||
       memcmp(&c->forward,f,sizeof(*f)) || memcmp(c->last,model->last,model->count*sizeof(u32)))return false;
    memcpy(source_commands(model)+model->words,c->push,c->words*sizeof(u32));
    model->words+=c->words;model->frames_used=c->frames;model->ops=c->ops;model->release=c->release;
    model->chain_frame=c->chain_frame;model->chainable=c->chainable;model->chain_system=c->chain_system;model->local_bound=c->local_bound;
    if(model->profile_step) {
        model->times[MOS_PROFILE_KERNELS]+=c->frames;model->times[MOS_PROFILE_DMA_BYTES]+=c->copy_bytes;model->times[MOS_PROFILE_ACQUIRES]+=c->acquires;
    }
    return true;
}
static void source_compute_cache_save(struct source_instance *model,const struct mos_native_forward *f,
                                     unsigned prefix_words,unsigned prefix_ops,unsigned prefix_release,
                                     u64 prefix_copy_bytes,u64 prefix_acquires) {
    struct source_compute_cache *c=&model->compiled;c->valid=false;
    if(model->training_programs || model->pending || model->round_cpu_write || !model->frames_used ||
       !model->count || model->count>SOURCE_REQUESTS || prefix_words>model->words ||
       model->words>source_stream_commands(model)/4 || model->words-prefix_words>ARRAY_SIZE(c->push))return;
    if(model->profile_step && (model->times[MOS_PROFILE_DMA_BYTES]<prefix_copy_bytes || model->times[MOS_PROFILE_ACQUIRES]<prefix_acquires))return;
    c->profiled=model->profile_step;
    c->copy_bytes=c->profiled?model->times[MOS_PROFILE_DMA_BYTES]-prefix_copy_bytes:0;
    c->acquires=c->profiled?model->times[MOS_PROFILE_ACQUIRES]-prefix_acquires:0;
    c->forward=*f;c->count=model->count;memcpy(c->last,model->last,model->count*sizeof(u32));
    c->prefix_words=prefix_words;c->prefix_ops=prefix_ops;c->prefix_release=prefix_release;
    c->words=model->words-prefix_words;
    memcpy(c->push,source_commands(model)+prefix_words,c->words*sizeof(u32));
    c->frames=model->frames_used;c->ops=model->ops;c->release=model->release;
    c->chain_frame=model->chain_frame;c->chainable=model->chainable;c->chain_system=model->chain_system;c->local_bound=model->local_bound;
    c->valid=true;
}
/* Image backing is released after upload; retain its coordinate system in
 * the Instance for every later weight view and training binding. */
static u64 source_weight_address(struct source_instance *model,u64 offset,u64 bytes) {
    if(offset<model->weight_file_offset)return 0;
    offset-=model->weight_file_offset;
    if(offset>model->weights.bytes || bytes>model->weights.bytes-offset)return 0;
    struct mos_selection selected;
    if(mos_group_select(&model->weights.group,0,~0U,&selected)||selected.variant==MOS_SELECT_WAIT)return 0;
    return selected.gpu+offset;
}
static u64 source_copy_alias_span(const struct source_instance *model) {
    u64 bytes=max_t(u64,model->input->bytes,source_layout_for(model)->scratch_bytes);
    u64 kv=(u64)model->input->layer_count*2*source_layout_for(model)->kv_region;
    bytes=max_t(u64,bytes,kv);
    return ALIGN(max_t(u64,bytes,2ULL<<30),2ULL<<20);
}
static const u8 *source_program_input(struct source_instance *model,const struct mos_native_program_source *input) {
    u64 offset=input->offset;
    if(model->image_streamed) {
        const struct mos_native_model_header *h=role_va(model->image.physical);
        if(offset<h->programs_offset || offset-h->programs_offset>h->programs_bytes ||
           input->bytes>h->programs_bytes-(offset-h->programs_offset))return NULL;
        offset=4096+offset-h->programs_offset;
    }
    if(offset>model->image.bytes || input->bytes>model->image.bytes-offset)return NULL;
    return role_va(model->image.physical+offset);
}
#include "native-image-binding.c"
static int source_stream_image_acquire_poll(struct source_instance *model) {
    if(model->image_held)return 1;
    if(!model->image_reader) {
        u64 bytes=model->input->bytes;
        int rc=model->input->disk_slot_valid?
            role_native_image_stream_open_for(model->input->disk_slot,&model->image_reader,&bytes):
            role_native_image_stream_open(&model->image_reader,&bytes);
        if(model->image_reader)model->image_streamed=true;
        if(rc)return rc;if(!model->image_reader)return -EIO;
        model->image_disk_bytes=bytes;
    }
    int rc=source_image_header_poll(model);if(rc!=1)return rc;
    /* A completed directory read consumes this pass's transport operation.
     * Return once after binding, before any program-bank read is issued. */
    bool bound=model->descriptor_bound;
    rc=source_image_directory_poll(model);if(rc!=1)return rc;
    if(!bound && model->descriptor_bound)return 0;
    struct mos_native_model_header expected;
    memcpy(&expected,role_va(model->image_header.physical),sizeof(expected));
    if(expected.programs_offset>expected.bytes ||
       expected.programs_bytes>expected.bytes-expected.programs_offset || expected.programs_bytes>~0U-4096)return -EINVAL;
    if(!model->image.allocated) {
        rc=source_backing(model,&model->image,0,4,4096+ALIGN(expected.programs_bytes,4096));if(rc)return rc;
        memcpy(role_va(model->image.physical),role_va(model->image_header.physical),4096);
        model->image_read.cursor=4096; /* this exact header already fenced */
    }
    rc=mos_native_image_read_poll(&model->image_read,model->image_reader,&expected,
        role_va(model->image.physical),model->image.bytes);
    if(rc!=1)return rc;
    model->weight_file_offset=expected.weights_offset;model->image_held=true;
    pr_info("ROLE_NATIVE_IMAGE_STREAM bytes=%llu program_ram=%llu weight_stage=1048576\n",model->image_disk_bytes,model->image.bytes);
    return 1;
}
/* Legacy callers drive the same bounded cursor. Owner activation uses poll
 * directly and yields between transport calls while retaining the reader. */
static int source_stream_image_acquire(struct source_instance *model) {
    int rc;while((rc=source_stream_image_acquire_poll(model))==0)role_pause();
    return rc==1?0:rc;
}
static int source_vllm_post(struct source_instance *,u64);
#include "native-relocation.c"
static int source_image_acquire_poll(struct source_instance *model) {
    if(!model->input || model->image_release_pending)return -EBUSY;
    if(model->image_held)return 1;
    int streamed=source_stream_image_acquire_poll(model);
    /* Only old embedded family0 inputs have no streaming descriptor. An
     * accepted/uncertain reader always retains its original source lease. */
    if(streamed!=-EOPNOTSUPP || model->image_reader || model->input->program_family ||
       model->input->directory_required)return streamed;
    u64 bytes;int rc=model->input->acquire(model->input->reader,&model->image.id,&bytes);if(rc)return rc;
    model->image_held=true;
    struct source_object *o=&model->image;
    rc=mos_role_object_location(o->id,&o->physical,&o->bytes,&o->tier);if(rc)return rc;
    if(o->tier || o->bytes<bytes)return -EINVAL;
    /* The byte count is logical input size, distinct from the rounded object. */
    if(bytes!=model->input->bytes || bytes<sizeof(struct mos_native_model_header))return -EINVAL;
    const struct mos_native_model_header *h=role_va(o->physical);
#ifndef MOS_NATIVE_RUNTIME_ONLY
    if(model->input->disk_slot_valid && memcmp(h,native_expected_header,sizeof(*h)))return -EINVAL;
#endif
    if(memcmp(h->magic,"MOSNAT01",8) || h->version!=2 ||
       h->header_bytes<sizeof(*h) || h->header_bytes>bytes ||
       h->attention_backend!=(model->input->program_family?2:1) || h->attention_maximum!=model->input->attention_maximum ||
       h->bytes!=bytes || h->weights_offset<h->header_bytes || h->tensors!=model->input->tensor_count ||
       h->programs!=model->input->program_count || h->programs_offset>bytes ||
       h->programs_bytes>bytes-h->programs_offset || bytes-h->programs_offset-h->programs_bytes>=4096 || h->rope_offset<h->weights_offset ||
       h->rope_offset-h->weights_offset<h->weights_bytes || h->rope_offset>h->programs_offset ||
       h->rope_bytes>h->programs_offset-h->rope_offset)return -EINVAL;
    model->weight_file_offset=h->weights_offset;
    return 1;
}
static int source_image_acquire(struct source_instance *model) {
    int rc;while((rc=source_image_acquire_poll(model))==0)role_pause();
    return rc==1?0:rc;
}
/* Keep a successful put distinct from backing release. A failed release
 * is retried on this same Image without consuming the borrower twice. */
static int source_image_drop(struct source_instance *model) {
    if(model->image.mapped || model->ce_load.lease || model->load_copy_active)return -EBUSY;
    if(model->image_streamed) {
        if(model->pending)return -EBUSY;
        int rc=source_retire_object(&model->image);if(rc)return rc;
        if(model->image_reader){rc=role_native_image_stream_close(model->image_reader);if(rc)return rc;model->image_reader=NULL;}
        rc=source_retire_object(&model->image_header);if(rc)return rc;
        model->image_streamed=model->image_held=model->image_header_read=false;
        memset(&model->image_read,0,sizeof(model->image_read));
        memset(&model->image,0,sizeof(model->image));return 0;
    }
    if(model->image_held) {
        int rc=model->input->put(model->input->reader);if(rc)return rc;
        model->image_held=false;model->image_release_pending=true;
    }
    if(model->image_release_pending) {
        int rc=model->input->release(model->input->reader);if(rc)return rc;
        model->image_release_pending=false;
        memset(&model->image,0,sizeof(model->image));
    }
    return 0;
}
/* The component input remains deliberately unable to enter model serving. */
static int source_image_present(void) {
    void *reader=NULL;u64 streamed_bytes;
    int streamed=role_native_image_stream_open(&reader,&streamed_bytes);
    if(!streamed) {
        /* Presence is not admission. The owner reads/checks the actual page
         * into its aligned RAM Object. Do not DMA into an unaligned probe
         * stack buffer or reject a v3 input for its changed total size here. */
        int present=streamed_bytes>=4096?1:-EINVAL;
        int closed=role_native_image_stream_close(reader);
        return closed?closed:present;
    }
    if(streamed!=-EOPNOTSUPP || source_default_image.program_family)return streamed;
    struct mos_object_id id;u64 bytes,physical,capacity;u32 tier;
    const struct source_image *input=&source_default_image;
    int rc=input->acquire(input->reader,&id,&bytes);if(rc)return rc;
    rc=mos_role_object_location(id,&physical,&capacity,&tier);
    int present=!rc && !tier && bytes>=8 && capacity>=bytes && !memcmp(role_va(physical),"MOSNAT01",8);
    int put=input->put(input->reader);return rc?rc:put?put:present;
}
static int source_program_load(struct source_instance *model,unsigned index,const struct mos_native_program_source *input,
    const struct mos_native_symbol *symbols,size_t symbol_count) {
    model->compiled.valid=false;model->frame_constants_ready=false;
    if(input->offset>model->input->bytes || input->bytes>model->input->bytes-input->offset)return -EINVAL;
    const u8 *elf=source_program_input(model,input);size_t bytes;if(!elf)return -EINVAL;
    int rc=mos_native_module_bytes(elf,input->bytes,&bytes);if(rc)return rc;
    struct source_program *p=&model->program[index];
    /* Immutable instructions belong in cached VID memory. Shared SYS mappings
     * remain uncached for CPU rewrite coherence; never relax their policy.
     * Relocate against the final owned VA in CPU staging, then copy/fence it. */
    rc=source_alloc(model,&p->object,1,4,bytes);if(rc)return rc;
    if(!model->staging.mapped || p->object.bytes>model->staging.bytes ||
       p->object.bytes>~0U)return -EINVAL;
    /* The ELF loader clears its complete image extent before relocation.
     * Clear only allocator padding that the GPU copy also publishes, rather
     * than the maximum staging allocation once again for every Program. */
    memset((u8 *)role_va(model->staging.physical)+bytes,0,p->object.bytes-bytes);
    rc=mos_native_load(elf,input->bytes,p->object.va,role_va(model->staging.physical),p->object.bytes,
        symbols,symbol_count);if(rc)return rc;
    rc=source_copy_sync(model,model->staging.va,p->object.va,p->object.bytes);if(rc)return rc;
    if(input->function_only) {p->ready=true;return 0;}
    rc=mos_native_entry_template(elf,input->bytes,(const u8 *)input->entry,strlen(input->entry),p->object.va,
        model->frames.va,p->bank,sizeof(p->bank),&model->windows,&p->entry);
    if(!rc)p->ready=true;return rc;
}
static u64 source_tensor(struct source_instance *model,const char *name) {
    for(unsigned i=0;i<model->input->tensor_count;i++) {
        const struct mos_native_tensor_source *s=&model->input->tensors[i];
        if(strcmp(s->name,name))continue;
        return source_weight_address(model,s->offset,s->bytes);
    }
    return 0;
}
static u64 source_scratch(struct source_instance *model,u64 *cursor,u64 bytes) {
    bytes=ALIGN(bytes,4096);
    if(*cursor>model->scratch.bytes || bytes>model->scratch.bytes-*cursor)return 0;
    u64 va=model->scratch.va+*cursor;*cursor+=bytes;return va;
}
static u64 source_meta(struct source_instance *model,u64 *cursor,u64 bytes) {
    bytes=ALIGN(bytes,4096);
    if(*cursor>model->metadata.bytes || bytes>model->metadata.bytes-*cursor)return 0;
    u64 va=model->metadata.va+*cursor;*cursor+=bytes;return va;
}
static void *source_meta_cpu(struct source_instance *model,u64 va) {
    return role_va(model->metadata.physical+va-model->metadata.va);
}
static int source_metadata_bind(struct source_instance *model) {
    struct mos_native_forward *f=&model->forward;u64 cursor=0;
#define SOURCE_META(field,bytes) do {f->field=source_meta(model,&cursor,bytes);if(!f->field)return -ENOSPC;} while(0)
    SOURCE_META(ids,source_layout_for(model)->rows*8);SOURCE_META(positions,source_layout_for(model)->rows*8);SOURCE_META(slots,source_layout_for(model)->rows*8);
    SOURCE_META(lengths,source_layout_for(model)->rows*4);SOURCE_META(indptr,(source_layout_for(model)->rows+1)*4);
    SOURCE_META(indices,source_layout_for(model)->index_capacity*8);SOURCE_META(splits,source_layout_for(model)->rows*4);
    SOURCE_META(uneven,4096);SOURCE_META(tokens,SOURCE_REQUESTS*8);SOURCE_META(counter_zero,SOURCE_REQUESTS*4);SOURCE_META(qo,(SOURCE_REQUESTS+1)*8);
    if(source_image_for(model)->program_family) {
    model->vllm_metadata=source_meta(model,&cursor,source_layout_for(model)->vllm_metadata);
    if(!model->vllm_metadata)return -ENOSPC;
    }
#undef SOURCE_META
    return 0;
}
static int source_take_channel(struct source_instance *model) {
    if(model->lease)return 0;
    /* A native Instance runs on the producer's last idle channel, so it is
     * time-sliced with an expert-routed Model's waits on the first. */
    u32 channels=m3_native_channel_count();
    struct mos_native_aliases inherited;int rc=m3_native_channel_acquire_on(channels?channels-1:0,&inherited,&model->lease);if(rc)return rc;
    struct mos_native_channel_aliases aliases;static_assert(sizeof(inherited)==sizeof(aliases));memcpy(&aliases,&inherited,sizeof(aliases));
    return mos_native_channel_init(&model->channel,&aliases);
}
static int source_drop_channel(struct source_instance *model) {
    if(model->pending || model->move_stage || model->step_queued || model->ce_move.lease || model->ce_load.lease || model->load_copy_active || model->move_op.active)return -EBUSY;
    if(!model->lease)return 0;
    int rc=m3_native_channel_release(model->lease,mos_native_put(&model->channel));
    if(!rc)model->lease=0;return rc;
}
/* Conservative object footprint including each allocator's rounding and
 * alignment gap. Temporary input and retired staging are counted too: this
 * admits a complete load without borrowing another Instance's address range. */
static int source_va_add(u64 *total,u64 bytes) {
    u64 alignment=bytes>=2ULL<<20?2ULL<<20:4096;
    if(!bytes || bytes>~0ULL-(alignment-1))return -EINVAL;
    u64 rounded=ALIGN(bytes,alignment);
    if(rounded>~0ULL-(alignment-1) || *total>~0ULL-rounded-(alignment-1))return -EOVERFLOW;
    *total+=rounded+alignment-1;return 0;
}
static int source_reserve_addresses(struct source_instance *model,size_t *staging_bytes) {
    if(model->va_lease)return -EBUSY;
    u64 total=SOURCE_COPY_ALIAS_BYTES;int rc;
    *staging_bytes=0;u32 local_per_thread=16;
    for(unsigned i=0;i<model->input->program_count;i++) {
        const struct mos_native_program_source *input=&model->input->programs[i];size_t bytes;
        if(input->offset>model->input->bytes || input->bytes>model->input->bytes-input->offset)return -EINVAL;
        const u8 *elf=source_program_input(model,input);if(!elf)return -EINVAL;
        rc=mos_native_module_bytes(elf,input->bytes,&bytes);if(rc)return rc;
        if(bytes>*staging_bytes)*staging_bytes=bytes;
        if(!input->function_only) {
            struct mos_native_prepared requirements;
            rc=mos_native_requirements(elf,input->bytes,
                (const u8 *)input->entry,strlen(input->entry),&requirements);if(rc)return rc;
            local_per_thread=max_t(u32,local_per_thread,ALIGN(requirements.local_bytes,16));
        }
        rc=source_va_add(&total,bytes);if(rc)return rc;
    }
    model->local_storage.bytes_per_thread=local_per_thread;model->local_storage.tpc_slots=512;
    rc=mos_native_local_requirements(local_per_thread,512,&model->local_storage.bytes);if(rc)return rc;
    const struct mos_native_model_header *header=role_va(model->image.physical);
    u64 weights=header->programs_offset-header->weights_offset;
    const u64 objects[]={
        (u64)source_stream_frames(model)*SOURCE_FRAME_BYTES+source_stream_commands(model)+4096,
        (u64)source_stream_frames(model)*SOURCE_FRAME_BYTES,*staging_bytes,weights,
        source_layout_for(model)->metadata_bytes,
        model->image.bytes,source_layout_for(model)->scratch_bytes,model->local_storage.bytes,
    };
    for(unsigned i=0;i<ARRAY_SIZE(objects);i++){rc=source_va_add(&total,objects[i]);if(rc)return rc;}
    rc=source_va_add(&total,model->image.bytes);if(rc)return rc;
    if(!source_uses_captured_kv(model)) {
        rc=source_va_add(&total,(u64)model->input->layer_count*2*source_layout_for(model)->kv_region);if(rc)return rc;
    }
    if(model->input->training_forward_ids) {
        if(model->input->training_parameter_count>ARRAY_SIZE(model->training_objects))return -ENOSPC;
        for(unsigned i=0;i<model->input->training_parameter_count;i++) {
            for(unsigned j=0;j<ARRAY_SIZE(model->training_objects[i]);j++) {
                rc=source_va_add(&total,model->input->training_parameters[i].bytes);if(rc)return rc;
            }
        }
        rc=source_va_add(&total,409600);if(rc)return rc;
        rc=source_va_add(&total,source_training_receipt_bytes(model));if(rc)return rc;
        rc=source_va_add(&total,source_training_tape_bytes(model));if(rc)return rc;
        for(unsigned i=0;i<model->input->training_derivative_count;i++) {
            if(model->input->training_derivatives[i].output_bytes) {
                rc=source_va_add(&total,model->input->training_derivatives[i].output_bytes);if(rc)return rc;
            }
            if(model->input->training_derivatives[i].workspace_bytes) {
                rc=source_va_add(&total,model->input->training_derivatives[i].workspace_bytes);if(rc)return rc;
            }
        }
        if(model->training_gate_up_program){rc=source_va_add(&total,MOS_TRAINING_HEAD_BYTES);if(rc)return rc;}
        if(model->training_silu_program){rc=source_va_add(&total,MOS_TRAINING_GATE_UP_BYTES);if(rc)return rc;}
        if(model->training_down_program){rc=source_va_add(&total,MOS_TRAINING_DOWN_GRADIENT_BYTES);if(rc)return rc;}
        if(model->training_norm_program){rc=source_va_add(&total,MOS_TRAINING_HEAD_BYTES);if(rc)return rc;}
        if(model->training_head_program){
            rc=source_va_add(&total,MOS_TRAINING_HEAD_BYTES);if(rc)return rc;
            rc=source_va_add(&total,2*MOS_TRAINING_NORM_INPUTS_BYTES);if(rc)return rc;
        }
        if(model->training_loss_programs) {
            rc=source_va_add(&total,MOS_TRAINING_LOGITS_BYTES);if(rc)return rc;
            rc=source_va_add(&total,8192);if(rc)return rc;
            rc=source_va_add(&total,4096);if(rc)return rc;
        }
    }
    if(total>~0ULL-((2ULL<<20)-1))return -EOVERFLOW;
    total=ALIGN(total,2ULL<<20);
    u64 ticket,base;
    /* The VA an unloaded model kept comes back with its VRAM Objects, so the
     * page tables it built map the same addresses again. */
    if(source_held_va.ticket && source_held_va.bytes!=total) {
        rc=mos_role_gpu_va_release(source_held_va.ticket);if(rc)return rc;
        source_held_va.ticket=0;
    }
    if(source_held_va.ticket){ticket=source_held_va.ticket;base=source_held_va.base;source_held_va.ticket=0;}
    else {rc=mos_role_gpu_va_acquire(total,2ULL<<20,&ticket,&base);if(rc)return rc;}
    /* The address broker admits this lease in the active Image domain and
     * excludes the owner windows and immutable Image mappings. */
    model->va_lease=ticket;model->va_base=base;model->va_bytes=total;
    model->next_va=base;model->move_va=base+total-SOURCE_COPY_ALIAS_BYTES;
    pr_info("M5_NATIVE_VA_RESERVED ticket=%llu base=%llx bytes=%llu copy_alias=%llx\n",ticket,base,total,model->move_va);
    return 0;
}
/* Actual persistent Job objects. Initial bytes are immutable EFI inputs;
 * each Instance owns distinct RAM tensors. Moments are separate zero or
 * explicitly restored objects; restoring stock state is no native update.
 * This is binding only: no Step, gradient or training completion is invented. */
static int source_training_bind(struct source_instance *model) {
    const struct source_image *in=model->input;
    if(!in->training_parameter_count)return in->training_initial || in->training_parameters?-EINVAL:0;
    if(model->training_job.bound || !model->training_programs || in->training_parameter_count!=112 ||
       !in->training_initial || !in->training_parameters || in->training_initial_bytes!=36700160ULL)return -EINVAL;
    if(in->training_step>1 || (in->training_step==0 && (in->training_moments || in->training_moment_bytes)) ||
       (in->training_step==1 && (!in->training_moments || in->training_moment_bytes!=2*in->training_initial_bytes)))return -EINVAL;
    struct mos_object_id ids[112*3];u64 cursor=0;
    for(unsigned i=0;i<112;i++) {
        const struct mos_training_initial_parameter *p=&in->training_parameters[i];
        unsigned within=i%4;u64 bytes=within==1?524288:262144;
        if(p->offset!=cursor || p->bytes!=bytes || cursor>in->training_initial_bytes ||
           bytes>in->training_initial_bytes-cursor)return -EINVAL;
        for(unsigned j=0;j<3;j++) {
            struct source_object *o=&model->training_objects[i][j];
            if(o->allocated)return -EBUSY;
            int rc=mos_role_ram_alloc(0,bytes,4096,&o->id);if(rc)return rc;
            o->allocated=true;
            rc=mos_role_object_location(o->id,&o->physical,&o->bytes,&o->tier);if(rc)return rc;
            if(o->tier || o->bytes!=bytes)return -EINVAL;
            if(j && in->training_moments)memcpy(role_va(o->physical),in->training_moments+2*cursor+(j-1)*bytes,bytes);
            else if(j)memset(role_va(o->physical),0,bytes);
            else memcpy(role_va(o->physical),in->training_initial+cursor,bytes);
            ids[i*3+j]=o->id;
        }
        cursor+=bytes;
    }
    if(cursor!=in->training_initial_bytes)return -EINVAL;
    int rc=mos_role_training_bind(model->training_job.storage,sizeof(model->training_job.storage),ids,ARRAY_SIZE(ids));
    if(rc)return rc;model->training_job.bound=true;
    if(in->training_forward_ids) {
        for(unsigned i=0;i<in->training_parameter_count;i++) {
            for(unsigned j=0;j<ARRAY_SIZE(model->training_objects[i]);j++) {
                struct source_object *tensor=&model->training_objects[i][j];
                model->next_va=ALIGN(model->next_va,4096);
                rc=source_map(model,tensor,model->next_va);if(rc)return rc;
                model->next_va+=tensor->bytes;
            }
            struct source_object *o=&model->training_objects[i][0];
            struct mos_native_lora_layer *layer=&model->lora.layers[i/4];
            switch(i%4) {
            case 0:layer->a_q=o->va;break;case 1:layer->b_q=o->va;break;
            case 2:layer->a_v=o->va;break;case 3:layer->b_v=o->va;break;
            }
        }
        rc=source_alloc(model,&model->training_scratch,1,0,409600);if(rc)return rc;
        rc=source_alloc(model,&model->training_readback,0,0,source_training_receipt_bytes(model));if(rc)return rc;
        rc=source_alloc(model,&model->training_tape,1,0,source_training_tape_bytes(model));if(rc)return rc;
        if(model->training_loss_programs) {
            rc=source_alloc(model,&model->training_gradient,1,3,MOS_TRAINING_LOGITS_BYTES);if(rc)return rc;
            rc=source_alloc(model,&model->training_loss_workspace,1,0,8192);if(rc)return rc;
            rc=source_alloc(model,&model->training_labels,0,0,4096);if(rc)return rc;
            for(unsigned i=0;i<64;i++)if(in->training_forward_labels[i]>=source_image_for(model)->vocab_size)return -EINVAL;
            memcpy(role_va(model->training_labels.physical),in->training_forward_labels,64*sizeof(u64));
        }
        if(model->training_head_program) {
            rc=source_alloc(model,&model->training_hidden_gradient,1,3,MOS_TRAINING_HEAD_BYTES);if(rc)return rc;
            rc=source_alloc(model,&model->training_norm_inputs,1,0,2*MOS_TRAINING_NORM_INPUTS_BYTES);if(rc)return rc;
        }
        if(model->training_norm_program) {
            rc=source_alloc(model,&model->training_norm_gradient,1,3,MOS_TRAINING_HEAD_BYTES);if(rc)return rc;
        }
        if(model->training_down_program) {
            rc=source_alloc(model,&model->training_down_gradient,1,3,MOS_TRAINING_DOWN_GRADIENT_BYTES);if(rc)return rc;
        }
        if(model->training_silu_program) {
            rc=source_alloc(model,&model->training_silu_gradient,1,3,MOS_TRAINING_GATE_UP_BYTES);if(rc)return rc;
        }
        if(model->training_gate_up_program) {
            rc=source_alloc(model,&model->training_gate_up_gradient,1,3,MOS_TRAINING_HEAD_BYTES);if(rc)return rc;
        }
        if(in->training_derivative_count>ARRAY_SIZE(model->training_derivatives))return -ENOSPC;
        for(unsigned i=0;i<in->training_derivative_count;i++) {
            if(in->training_derivatives[i].output_bytes) {
                rc=source_alloc(model,&model->training_derivatives[i],1,3,in->training_derivatives[i].output_bytes);if(rc)return rc;
            }
            if(in->training_derivatives[i].workspace_bytes) {
                rc=source_alloc(model,&model->training_workspaces[i],1,0,in->training_derivatives[i].workspace_bytes);if(rc)return rc;
            }
        }
        model->tape=(struct mos_native_lora_tape){model->training_tape.va,source_training_tape_bytes(model),model->training_norm_inputs.va,in->training_qkv_layer_bytes,in->training_layer_tape};
        model->lora.partial=model->training_scratch.va;
        model->lora.z=model->lora.partial+131072;model->lora.delta=model->lora.z+16384;
    }
    pr_info("M7_TRAINING_JOB_BOUND parameters=112 persistent_tensors=336 weight_bytes=%llu moment_bytes=%llu gradients=0 steps=0 reference_step=%u restored_moments=%u\n",cursor,2*cursor,in->training_step,in->training_moments?1U:0U);
    return 0;
}
static int source_training_release(struct source_instance *model) {
    if(model->training_job.bound) {
        int rc=mos_role_training_release(model->training_job.storage);if(rc)return rc;
        model->training_job.bound=false;
    }
    for(unsigned i=112;i;i--)for(unsigned j=3;j;j--) {
        int rc=source_retire_object(&model->training_objects[i-1][j-1]);if(rc)return rc;
    }
    return 0;
}
static int source_activation_error(const char *phase,unsigned line,int rc) {
    pr_err("MODEL_ACTIVATION_ERROR phase=%s line=%u status=%d\n",phase,line,rc);
    return rc;
}
static void source_kv_pool_init(struct source_instance *);
static int source_kv_reserve(struct source_instance *,u64 bytes);
static int source_kv_resize(struct source_instance *,u32 chunks);
#include "native-vllm-owner.c"
/* Initial activation is separate from Request/placement Steps. A poll retires
 * bounded work and never publishes Ready before the final MMU/setup fences.
 * Program materialization and individual disk reads still use synchronous
 * platform APIs; the whole weight upload no longer blocks the owner loop. */
static u64 source_storage_serial; /* owner-serialized, distinct from reusable VA leases */
static int source_load_post(struct source_instance *model,const struct source_image *input) {
    if(!model || !input)return -EINVAL;
    if(input->program_family>1)return -EOPNOTSUPP;
    if(!input->directory_required) {
        struct source_layout layout;int supported=source_layout_derive(input,&layout);if(supported)return supported;
    }
    int training=input->directory_required?0:source_lora_programs(input);if(training<0)return training;
    int loss=input->directory_required?0:source_loss_programs(input);if(loss<0)return loss;
    int rc=source_bind_image(model,input);if(rc)return source_activation_error("source_load",__LINE__,rc);
    if(model->live)return 0;
    if(model->load_phase)return -EBUSY;
    if(source_storage_serial==~0ULL)return -EOVERFLOW;
    model->storage_owner=++source_storage_serial;
    model->load_phase_at=role_now_ns();
    model->training_programs=training;model->training_loss_programs=loss;
    for(unsigned i=0;loss && i<input->program_count;i++) {
        if(!strcmp(input->programs[i].role,"head_gradient"))model->training_head_program=true;
        if(!strcmp(input->programs[i].role,"final_norm_gradient"))model->training_norm_program=true;
        if(!strcmp(input->programs[i].role,"mlp_down_gradient"))model->training_down_program=true;
        if(!strcmp(input->programs[i].role,"silu_gradient"))model->training_silu_program=true;
        if(!strcmp(input->programs[i].role,"gate_up_gradient"))model->training_gate_up_program=true;
    }
    model->load_phase=1;return 0;
}
static int source_load_prepare(struct source_instance *model) {
    int rc=source_image_acquire_poll(model);
    if(rc!=1)return rc<0?source_activation_error("source_load",__LINE__,rc):0;
    if(source_stream_frames(model)>SOURCE_FRAME_CAPACITY || source_stream_commands(model)>SOURCE_COMMAND_CAPACITY)return -ENOSPC;
    rc=m3_gpu_placement(&model->placement);if(rc)return source_activation_error("source_load",__LINE__,rc);
    if(model->placement.version!=M3_OWNER_PLACEMENT_VERSION ||
       model->placement.va&((1ULL<<32)-1) || model->placement.va_bytes<=8ULL<<30 ||
       model->placement.va>=1ULL<<40)return -EINVAL;
    model->windows=(struct mos_native_windows){model->placement.va+(4ULL<<30),model->placement.va};
    if(model->placement.va_bytes<12ULL<<30 || model->placement.va_bytes&((2ULL<<20)-1) ||
       model->placement.va_bytes>(1ULL<<40)-model->placement.va)return -EINVAL;
    size_t staging_bytes;
    rc=source_reserve_addresses(model,&staging_bytes);if(rc)return source_activation_error("source_load",__LINE__,rc);
    rc=source_alloc(model,&model->frame_input,0,4,(u64)source_stream_frames(model)*SOURCE_FRAME_BYTES+source_stream_commands(model)+4096+
        ALIGN((u64)source_stream_frames(model)*16,4096));if(rc)return source_activation_error("source_load",__LINE__,rc);
    rc=source_alloc(model,&model->frames,1,4,(u64)source_stream_frames(model)*SOURCE_FRAME_BYTES);if(rc)return source_activation_error("source_load",__LINE__,rc);
    rc=source_alloc(model,&model->staging,0,4,staging_bytes);if(rc)return source_activation_error("source_load",__LINE__,rc);
    model->load_phase=2;return 0;
}
static int source_load_program(struct source_instance *model) {
    const struct mos_native_program_source *fault=NULL,*asmfuncs=NULL;
    for(unsigned j=0;j<model->input->program_count;j++) {
        if(!strcmp(model->input->programs[j].role,"assertfail"))fault=&model->input->programs[j];
        if(!strcmp(model->input->programs[j].role,"assertfail_asm"))asmfuncs=&model->input->programs[j];
    }
    if(!fault || !fault->function_only || (asmfuncs && !asmfuncs->function_only))return -EINVAL;
    if(model->load_phase==2 && !asmfuncs){model->load_phase=3;return 0;}
    if(model->load_phase==4) {
        while(model->load_program<SOURCE_PROGRAM_ROLES && !source_program_role(model,model->load_program))model->load_program++;
        if(model->load_program==SOURCE_PROGRAM_ROLES){model->load_phase=5;return 0;}
    }
    int rc=source_take_channel(model);if(rc==-EBUSY || rc==-EAGAIN)return 0;if(rc)return rc;
    /* One original module, including its exact upload fence, per pass. */
    size_t offset;const u8 *elf;
    if(model->load_phase==2) {
        elf=source_program_input(model,asmfuncs);if(!elf)return -EINVAL;
        rc=source_program_load(model,SOURCE_FAULT_ROLE+1,asmfuncs,NULL,0);if(rc)return rc;
        rc=mos_native_function_offset(elf,asmfuncs->bytes,(const u8 *)"__cuda_syscall_asmFuncs",23,&offset);if(rc)return rc;
        model->load_table=model->program[SOURCE_FAULT_ROLE+1].object.va+offset;
        model->load_phase=3;
    } else if(model->load_phase==3) {
        const struct mos_native_symbol table={(const u8 *)"__cuda_syscall_asmFuncs",23,model->load_table};
        rc=source_program_load(model,SOURCE_FAULT_ROLE,fault,asmfuncs?&table:NULL,asmfuncs?1:0);if(rc)return rc;
        elf=source_program_input(model,fault);if(!elf)return -EINVAL;
        rc=mos_native_function_offset(elf,fault->bytes,(const u8 *)"__assertfail",12,&offset);if(rc)return rc;
        model->load_assertion=model->program[SOURCE_FAULT_ROLE].object.va+offset;
        model->load_phase=4;
    } else {
        unsigned i=model->load_program;
        const struct mos_native_symbol assertion={(const u8 *)"__assertfail",12,model->load_assertion};
        bool lora=i==MOS_NATIVE_LORA_ADD_Q_ROLE || i==MOS_NATIVE_LORA_ADD_V_ROLE;
        if(lora && !model->training_programs){model->load_program++;return source_drop_channel(model);}
        const struct mos_native_program_source *input=NULL;
        for(unsigned j=0;j<model->input->program_count;j++)
            if(!strcmp(model->input->programs[j].role,source_program_role(model,i)))input=&model->input->programs[j];
        /* Retained Images without the new variant still qualify their old
         * shapes; using the absent role fails before channel publication. */
        if(!input && i>=MOS_NATIVE_T64X256_K32_ROLE){model->load_program++;return source_drop_channel(model);}
        if(!input || input->function_only)return -EINVAL;
        rc=source_program_load(model,i,input,&assertion,1);
        if(rc){pr_err("M6_NATIVE_MODEL_INPUT_FAIL role=%s status=%d\n",input->role,rc);return rc;}
        pr_info("M6_NATIVE_MODEL_PROGRAM role=%s bytes=%llu parameter_bytes=%u tier=%u\n",input->role,model->program[i].object.bytes,model->program[i].entry.parameter_bytes,model->program[i].object.tier);
        if(lora && model->program[i].entry.parameter_bytes!=48)return -EINVAL;
        model->load_roles++;
        model->program[i].dynamic_shared=input->dynamic_shared;
        if(!model->input->program_family && i==MOS_NATIVE_METADATA_ROLE && (input->max_sequences< source_layout_for(model)->rows || input->dynamic_shared!=16))return -EINVAL;
        if(model->input->program_family) {
        if(i>=20 || !input->origin)return -EINVAL;
        model->vllm_bank[i]=(struct mos_vllm8b_loaded_v2){.version=2,.structure_bytes=sizeof(model->vllm_bank[i]),
            .generation=1,.handle=i,.max_dynamic_shared=input->dynamic_shared,
            .origin=(const u8 *)input->origin,.origin_bytes=strlen(input->origin),
            .entry=(const u8 *)input->entry,.entry_bytes=strlen(input->entry),.prepared=&model->program[i].entry};
        }

        model->load_program++;
    }
    return source_drop_channel(model);
}
static int source_load_weights(struct source_instance *model) {
    const struct mos_native_model_header *header=role_va(model->image.physical);
    u64 weight_bytes=header->programs_offset-header->weights_offset;
    /* Streaming reuses its existing mapped staging only after each fence. */
    if(!model->image_streamed){int rc=source_retire_object(&model->staging);if(rc)return rc;}
    pr_info("ROLE_MODEL_ACTIVATE phase=programs elapsed_ns=%llu\n",role_now_ns()-model->load_phase_at);
    model->load_phase_at=role_now_ns();
    int rc=source_alloc(model,&model->weights,1,0,weight_bytes);if(rc)return rc;
    rc=source_alloc(model,&model->metadata,0,0,source_layout_for(model)->metadata_bytes);if(rc)return rc;
    if(!model->image_streamed) {
        u64 temporary=(model->move_va-model->image.bytes)&~((2ULL<<20)-1);
        rc=source_map(model,&model->image,temporary);if(rc)return rc;
    }
    model->load_weight_bytes=weight_bytes;model->load_phase=6;return 0;
}
/* The private signal page is mapped for the whole Instance lifetime. CE
 * activation commands [512,580) and release [640,644) do not alias compute
 * words0..3, profiling +32, ce_move [64,132)/+256 or the next stamp page. */
static int source_load_weight_poll(struct source_instance *model) {
    int rc;
    if(model->load_copy_active) {
        rc=model->ce_load.lease?mos_ce_transfer_poll(&model->ce_load):source_poll_stream(model);
        if(rc!=1) {
            if(!rc && role_now_ns()>=model->load_copy_deadline)return -ETIMEDOUT;
            return rc;
        }
        model->load_copy_active=false;model->load_weight_at+=model->load_chunk;
        if(!model->ce_load.lease){rc=source_drop_channel(model);if(rc)return rc;}
        return 0;
    }
    if(model->load_weight_at==model->load_weight_bytes) {
        rc=mos_ce_transfer_release(&model->ce_load);if(rc)return rc;
        model->load_phase=7;return 0;
    }
    if(!model->ce_load.lease) {
        rc=mos_ce_transfer_acquire(&model->ce_load);
        if(rc && model->ce_load.lease)return rc;
        if(rc && rc!=-ENODEV && rc!=-EBUSY && rc!=-EAGAIN)return rc;
        if(rc) {
            rc=source_take_channel(model);if(rc==-EBUSY || rc==-EAGAIN)return 0;if(rc)return rc;
        }
    }
    u64 from;u64 left=model->load_weight_bytes-model->load_weight_at;
    u32 n=min_t(u64,left,model->image_streamed?min_t(u64,1U<<20,model->staging.bytes):1ULL<<30);
    if(model->image_streamed) {
        n&=~511U;if(!n)return -EINVAL;
        rc=role_native_image_stream_read(model->image_reader,model->weight_file_offset+model->load_weight_at,
            role_va(model->staging.physical),n);if(rc)return rc;
        from=model->staging.va;
    } else from=model->image.va+model->weight_file_offset+model->load_weight_at;
    model->load_chunk=n;
    if(model->ce_load.lease) {
        wmb();
        rc=mos_ce_transfer_start(&model->ce_load,from,model->weights.va+model->load_weight_at,n,
            source_signal_va(model)+512,source_signal(model)+128,
            source_signal_va(model)+640,source_signal(model)+160,++model->load_release);
    } else {
        rc=source_reset_stream(model);if(rc)return rc;
        struct mos_native_model_op op={.kind=1,.source=from,.destination=model->weights.va+model->load_weight_at,.copy_bytes=n};
        rc=source_emit(model,&op);if(!rc)rc=source_post(model);
    }
    if(rc)return rc;
    model->load_copy_active=true;model->load_copy_deadline=role_now_ns()+10ULL*1000000000;
    return 0;
}
static int source_load_uploaded(struct source_instance *model) {
    int rc;
    if(model->image_streamed){rc=source_retire_object(&model->staging);if(rc)return rc;}
    else {
        /* Preserve the map ownership bit until its exact unmap fence. */
        rc=mos_role_gpu_unmap(model->image.map);if(rc)return rc;
        rc=source_wait_map(model->image.map);if(rc)return rc;model->image.mapped=false;
    }
    pr_info("M6_NATIVE_MODEL_UPLOAD_PASS bytes=%llu release=%u\n",model->load_weight_bytes,model->load_release);
    pr_info("ROLE_MODEL_ACTIVATE phase=weights elapsed_ns=%llu\n",role_now_ns()-model->load_phase_at);
    model->load_phase_at=role_now_ns();model->load_phase=8;return 0;
}
static int source_load_buffers(struct source_instance *model) {
    const struct source_image *input=model->input;
    unsigned role_count=model->load_roles;
    u64 weight_bytes=model->load_weight_bytes;
    int rc;
    if(!source_uses_captured_kv(model)) {
        rc=source_kv_reserve(model,(u64)model->input->layer_count*2*source_layout_for(model)->kv_region);if(rc)return source_activation_error("source_load",__LINE__,rc);
    }
    rc=source_alloc(model,&model->scratch,1,0,source_layout_for(model)->scratch_bytes);if(rc)return source_activation_error("source_load",__LINE__,rc);
    /* Complete architecture-capacity arena, sized from the maximum local
     * requirement of the admitted Programs before any launch is accepted. */
    model->next_va=ALIGN(model->next_va,1ULL<<17);
    rc=source_alloc(model,&model->local,1,0,model->local_storage.bytes);if(rc)return source_activation_error("source_load",__LINE__,rc);
    model->local_storage.address=model->local.va;
    struct mos_native_forward *f=&model->forward;
    f->kv_slots=source_kv_slots(model);f->max_sequences=8192;f->metadata_shared=16;
    /* SGLang's live split policy and the linear recipes take the device's
     * own compute units, as its GSP reported them at bring-up. */
    u32 units;rc=m3_gpu_compute_units(&units);if(rc)return source_activation_error("source_load",__LINE__,rc);
    f->device_cores=units;f->down_splits=8;f->epsilon_bits=input->epsilon_bits;f->attention_maximum=model->input->attention_maximum;
    f->embedding=source_tensor(model,"model.embed_tokens.weight");f->head=source_tensor(model,"lm_head.weight");
    f->rope=source_tensor(model,"rotary.cos_sin");f->final_norm=source_tensor(model,"model.norm.weight");
    if(!f->embedding || !f->head || !f->rope || !f->final_norm)return -EINVAL;
    f->layer_count=input->layer_count;f->hidden_size=input->hidden_size;
    f->intermediate_size=input->intermediate_size;f->query_heads=input->query_heads;
    f->kv_heads=input->kv_heads;f->head_dim=input->head_dim;f->vocab_size=input->vocab_size;
    /* A source-compiled Image carries the upstream SGLang norm kernels;
     * the retained one carries FlashInfer's CuTe norms. */
    for(unsigned i=0;i<input->program_count;i++)
        if(!strcmp(input->programs[i].role,"rms_norm"))
            f->norm_abi=!strncmp(input->programs[i].entry,"_ZN6sglang",10);
    rc=mos_role_ram_alloc(4,(u64)f->layer_count*sizeof(*f->layers),64,&model->layer_storage.id);
    if(rc)return rc;model->layer_storage.allocated=true;
    rc=mos_role_object_location(model->layer_storage.id,&model->layer_storage.physical,&model->layer_storage.bytes,&model->layer_storage.tier);
    if(rc)return rc;
    f->layers=role_va(model->layer_storage.physical);
    memset(f->layers,0,(u64)f->layer_count*sizeof(*f->layers));
    for(unsigned i=0;i<f->layer_count;i++) {
        struct mos_native_layer *l=&f->layers[i];char name[96];
#define SOURCE_WEIGHT(field,suffix) do {snprintf(name,sizeof(name),"model.layers.%u." suffix,i);l->field=source_tensor(model,name);if(!l->field)return -EINVAL;} while(0)
        SOURCE_WEIGHT(input_norm,"input_layernorm.weight");SOURCE_WEIGHT(qkv_weight,"self_attn.qkv_proj.weight");
        SOURCE_WEIGHT(q_norm,"self_attn.q_norm.weight");SOURCE_WEIGHT(k_norm,"self_attn.k_norm.weight");
        SOURCE_WEIGHT(output_weight,"self_attn.o_proj.weight");SOURCE_WEIGHT(post_norm,"post_attention_layernorm.weight");
        SOURCE_WEIGHT(gate_up_weight,"mlp.gate_up_proj.weight");SOURCE_WEIGHT(down_weight,"mlp.down_proj.weight");
#undef SOURCE_WEIGHT
        rc=source_kv_layer(model,i,&l->k,&l->v);if(rc)return source_activation_error("source_load",__LINE__,rc);
    }
    u64 cursor=0;
#define SOURCE_BUFFER(field,bytes) do {f->field=source_scratch(model,&cursor,bytes);if(!f->field)return -ENOSPC;} while(0)
    SOURCE_BUFFER(residual,(u64)source_layout_for(model)->rows*source_layout_for(model)->hidden_bytes);SOURCE_BUFFER(hidden,(u64)source_layout_for(model)->rows*source_layout_for(model)->hidden_bytes);
    SOURCE_BUFFER(qkv,(u64)source_layout_for(model)->rows*source_layout_for(model)->qkv_bytes);SOURCE_BUFFER(attention,(u64)source_layout_for(model)->rows*source_layout_for(model)->query_bytes);
    SOURCE_BUFFER(gate_up,(u64)source_layout_for(model)->rows*source_layout_for(model)->gate_bytes);SOURCE_BUFFER(activation,(u64)source_layout_for(model)->rows*source_layout_for(model)->activation_bytes);
    /* Decode workspaces follow admitted Request rows; prefill uses extend
     * attention and does not allocate decode partials per new token. */
    SOURCE_BUFFER(mid,(u64)SOURCE_REQUESTS*source_image_for(model)->query_heads*8*source_image_for(model)->head_dim*4);SOURCE_BUFFER(lse,(u64)SOURCE_REQUESTS*source_image_for(model)->query_heads*8*4);
    SOURCE_BUFFER(partial,(u64)source_layout_for(model)->rows*source_image_for(model)->hidden_size*8*2);SOURCE_BUFFER(selected,SOURCE_REQUESTS*source_layout_for(model)->hidden_bytes);
    SOURCE_BUFFER(logits,SOURCE_REQUESTS*source_image_for(model)->vocab_size*2);SOURCE_BUFFER(logits_f32,SOURCE_REQUESTS*source_image_for(model)->vocab_size*4);SOURCE_BUFFER(counters,4096);
    model->attention_metadata=source_scratch(model,&cursor,source_layout_for(model)->attn_bytes);if(!model->attention_metadata)return -ENOSPC;
    pr_info("M6_NATIVE_MODEL_CAPACITY rows=%u scratch_used=%llu scratch_owned=%llu kv_owned=%llu local_owned=%llu\n",
        source_layout_for(model)->rows,cursor,model->scratch.bytes,model->kv.bytes,model->local.bytes);
    pr_info("M6_NATIVE_WEIGHT_POLICY initial_tier=1 serving_tier=1 bytes=%llu stable_va=%llx\n",
        model->weights.bytes,model->weights.va);
#undef SOURCE_BUFFER
    rc=source_metadata_bind(model);if(rc)return source_activation_error("source_load",__LINE__,rc);
    if(model->input->program_family) {
    if(role_count!=20)return -EINVAL;
    rc=source_vllm_bind(model,&cursor);if(rc)return source_activation_error("vllm_bind",__LINE__,rc);
    }
    rc=source_training_bind(model);if(rc)return source_activation_error("source_load",__LINE__,rc);
    rc=source_drop_channel(model);if(rc)return source_activation_error("source_load",__LINE__,rc);
    /* Programs and tensors now have their own backing. The temporary input
     * mapping and every upload have fenced; no CPU/ELF user remains. */
    rc=source_image_drop(model);if(rc)return source_activation_error("source_load",__LINE__,rc);
    source_kv_pool_init(model);model->load_phase=9;model->live=true;
    pr_info("ROLE_MODEL_ACTIVATE phase=buffers elapsed_ns=%llu\n",role_now_ns()-model->load_phase_at);
    pr_info("M5_NATIVE_IMAGE_BOUND bytes=%llu tensors=%u programs=%u device_cores=%u attention_maximum=%u\n",
        input->bytes,input->tensor_count,input->program_count,f->device_cores,input->attention_maximum);
    pr_info("M6_NATIVE_MODEL_LOADED source_weights=%llu kernel_roles=%u layers=%u rm_linked=0 captured_graph=0\n",weight_bytes,role_count,f->layer_count);
    pr_info("M6_NATIVE_STORAGE_POLICY owner=%llu weight_bytes=%llu weight_source_bytes=%llu weight_va=%llx working=discard kv=discard\n",
        model->storage_owner,model->weights.bytes,weight_bytes,model->weights.va);
    return 0;
}
static int source_load_poll(struct source_instance *model) {
    if(!model)return -EINVAL;
    if(model->load_error)return model->load_error;
    if(model->live)return 1;
    int rc;
    switch(model->load_phase) {
    case 1:rc=source_load_prepare(model);break;
    case 2:case 3:case 4:rc=source_load_program(model);break;
    case 5:rc=source_load_weights(model);break;
    case 6:rc=source_load_weight_poll(model);break;
    case 7:rc=source_load_uploaded(model);break;
    case 8:rc=source_load_buffers(model);break;
    default:return -EINVAL;
    }
    if(rc<0)model->load_error=source_activation_error("source_load_poll",__LINE__,rc);
    return rc<0?rc:model->live?1:0;
}
/* Boot/legacy clients retain synchronous compatibility; polled controls call
 * post/poll directly and must keep pending activation out of indefinite HLT. */
static int source_load(struct source_instance *model,const struct source_image *input) {
    if(model->live)return source_bind_image(model,input);
    int rc=source_load_post(model,input);if(rc)return rc;
    while((rc=source_load_poll(model))==0)role_pause();
    return rc==1?0:rc;
}
static u32 source_kv_charge(u32 tokens) {
    return ((tokens+SOURCE_KV_BLOCK_TOKENS-1)/SOURCE_KV_BLOCK_TOKENS)*SOURCE_KV_BLOCK_TOKENS;
}
static u32 source_kv_chunk_limit(const struct source_instance *model) {
    return (source_kv_slots(model)+source_layout_for(model)->chunk_tokens-1)/source_layout_for(model)->chunk_tokens;
}
/* Blocks whose cells all lie in the first `chunks` chunks (cell zero is the
 * sentinel, so block b ends at cell 16b). */
static u32 source_kv_block_limit(const struct source_instance *model,u32 chunks) {
    u64 cells=min_t(u64,(u64)chunks*source_layout_for(model)->chunk_tokens,source_kv_slots(model));
    return cells?(u32)((cells-1)/SOURCE_KV_BLOCK_TOKENS):0;
}
static u32 source_kv_block_chunk(const struct source_instance *model,u32 block) {
    return block*SOURCE_KV_BLOCK_TOKENS/source_layout_for(model)->chunk_tokens;
}
static void source_kv_free_list(struct source_instance *model) {
    model->free_block=model->free_blocks=0;
    for(u32 b=source_kv_block_limit(model,model->kv_chunks);b;b--)if(!model->kv_blocks[b].refs) {
        model->kv_blocks[b].next=model->free_block;model->free_block=b;model->free_blocks++;
    }
}
static struct source_kv_piece *source_kv_pieces(struct source_instance *model,u32 chunk) {
    return (struct source_kv_piece *)role_va(model->kv_table.physical)+(u64)chunk*2*model->input->layer_count;
}
static int source_kv_piece_drop(struct source_kv_piece *p) {
    int rc=mos_role_gpu_unmap(p->map);if(!rc)rc=source_wait_map(p->map);
    return rc?rc:mos_role_object_free(p->id);
}
/* Map or unmap whole chunks at the top. A chunk with an allocated block
 * stays; growth stops at the first piece VRAM cannot hold (-ENOSPC). */
static int source_kv_resize(struct source_instance *model,u32 chunks) {
    if(source_uses_captured_kv(model) || !model->kv_table.allocated)return 0;
    u32 halves=2*model->input->layer_count;u64 region=source_layout_for(model)->kv_region;
    int rc=0;
    while(!rc && model->kv_chunks<chunks && model->kv_chunks<source_kv_chunk_limit(model)) {
        u32 c=model->kv_chunks;struct source_kv_piece *pieces=source_kv_pieces(model,c);
        u64 offset=(u64)c*SOURCE_KV_CHUNK_BYTES,bytes=min_t(u64,SOURCE_KV_CHUNK_BYTES,region-offset);
        u32 h=0;
        for(;h<halves;h++) {
            struct source_object piece={0};
            rc=mos_role_vram_alloc(1,bytes,bytes==SOURCE_KV_CHUNK_BYTES?SOURCE_KV_CHUNK_BYTES:4096,&piece.id);if(rc)break;
            rc=mos_role_object_location(piece.id,&piece.physical,&piece.bytes,&piece.tier);
            if(!rc)rc=source_map_post(model,&piece,model->kv.va+(u64)(h/2)*2*region+(u64)(h%2)*region+offset);
            if(!rc)rc=source_wait_map(piece.map);
            if(rc){if(mos_role_object_free(piece.id))return -EIO;break;}
            pieces[h]=(struct source_kv_piece){piece.id,piece.map};
        }
        if(rc){while(h--)if(source_kv_piece_drop(&pieces[h]))return -EIO;break;}
        model->kv_chunk_used[c]=0;model->kv_chunks++;
    }
    while(model->kv_chunks>chunks && !model->kv_chunk_used[model->kv_chunks-1]) {
        struct source_kv_piece *pieces=source_kv_pieces(model,model->kv_chunks-1);
        for(u32 h=0;h<halves;h++){int drop=source_kv_piece_drop(&pieces[h]);if(drop)return drop;}
        model->kv_chunks--;
    }
    source_kv_free_list(model);
    return rc;
}
static int source_kv_reserve(struct source_instance *model,u64 bytes) {
    struct source_object *o=&model->kv;
    if(o->allocated || model->kv_table.allocated)return -EINVAL;
    /* The bounded 8B provider owns one contiguous interleaved pool per layer.
     * Existing whole-object Move/parking and Request block leases apply. */
    if(model->input->program_family==1)return source_alloc(model,o,1,1,bytes);
    u64 entries=(u64)source_kv_chunk_limit(model)*2*model->input->layer_count;
    int rc=source_backing(model,&model->kv_table,0,4,entries*sizeof(struct source_kv_piece));if(rc)return rc;
    model->next_va=ALIGN(model->next_va,SOURCE_KV_CHUNK_BYTES);
    o->va=model->next_va;o->bytes=ALIGN(bytes,SOURCE_KV_CHUNK_BYTES);o->tier=1;o->physical=0;
    model->next_va+=o->bytes;
    model->kv_chunks=0;memset(model->kv_chunk_used,0,sizeof(model->kv_chunk_used));
    rc=source_kv_resize(model,SOURCE_KV_IDLE_CHUNKS);if(rc)return rc;
    o->allocated=o->mapped=true;
    return source_map_publish(model,o);
}
static void source_kv_pool_init(struct source_instance *model) {
    u32 count=(source_kv_slots(model)-1)/SOURCE_KV_BLOCK_TOKENS;
    for(u32 b=1;b<=count;b++)model->kv_blocks[b]=(struct source_kv_block){0};
    memset(model->kv_chunk_used,0,sizeof(model->kv_chunk_used));
    if(!model->kv_table.allocated)model->kv_chunks=source_kv_chunk_limit(model);
    source_kv_free_list(model);
}
static int source_admit_check(struct source_instance *model,u32 count,const struct mos_submission *items) {
    if(!model->live || model->retained || model->placement_queued || !count || count>SOURCE_REQUESTS || !items)return -EINVAL;
    u64 need=0;
    for(unsigned i=0;i<count;i++) {
        /* The original vLLM path currently takes a complete monolithic prompt
         * in its bounded metadata staging; refuse before accepting its Step. */
        if(source_image_for(model)->program_family && items[i].count>source_layout_for(model)->rows)return -EMSGSIZE;
        if(!items[i].count || items[i].count>=source_layout_for(model)->sequence || !items[i].budget ||
           items[i].budget>source_layout_for(model)->sequence-items[i].count)return -EINVAL;
        need+=source_kv_charge(items[i].count+items[i].budget-1);
    }
    if(need>(u64)((source_kv_slots(model)-1)/SOURCE_KV_BLOCK_TOKENS)*SOURCE_KV_BLOCK_TOKENS)return -EMSGSIZE;
    u64 room=(u64)model->free_blocks+source_kv_block_limit(model,source_kv_chunk_limit(model))-
             source_kv_block_limit(model,model->kv_chunks);
    return need>room*SOURCE_KV_BLOCK_TOKENS?-ENOSPC:0;
}
/* CPU metadata follows a Request's admitted demand, not Request x context.
 * GPU inputs are copied into the existing fenced Step metadata object. */
static int source_request_drop(struct source_instance *model,u32 owner) {
    int rc=source_retire_object(&model->request_data[owner]);if(rc)return rc;
    model->prompt[owner]=model->slot[owner]=NULL;return 0;
}
static int source_request_allocate(struct source_instance *model,u32 owner,u32 tokens,u32 slots) {
    if(owner>=SOURCE_OWNERS)return -EINVAL;
    struct source_object *o=&model->request_data[owner];
    if(o->allocated)return -EBUSY;
    u64 bytes=((u64)tokens+slots)*sizeof(u32);
    int rc=mos_role_ram_alloc(4,bytes,64,&o->id);if(rc)return rc;
    o->allocated=true;
    rc=mos_role_object_location(o->id,&o->physical,&o->bytes,&o->tier);
    if(!rc && (o->tier || o->bytes<bytes))rc=-EINVAL;
    if(rc){int drop=source_request_drop(model,owner);return drop?drop:rc;}
    model->slot[owner]=role_va(o->physical);
    model->prompt[owner]=model->slot[owner]+slots;
    memset(model->slot[owner],0,(size_t)slots*sizeof(u32));
    return 0;
}
static int source_reserve_budget(struct source_instance *model,const struct mos_work *w,const u32 *prompt,u32 budget) {
    unsigned owner=w->handle.slot;
    if(!model->live || model->retained || model->placement_queued || owner>=SOURCE_REQUESTS || !w->request || model->owners[owner] ||
       !w->count || w->count>=source_layout_for(model)->sequence || !prompt || !budget ||
       budget>source_layout_for(model)->sequence-w->count)return -EINVAL;
    for(unsigned i=0;i<w->count;i++)if(prompt[i]>=source_image_for(model)->vocab_size)return -EINVAL;
    u32 need=w->count+budget-1;
    u32 charge=source_kv_charge(need);
    /* Grow by whole chunks from the shared VRAM budget as Requests arrive. */
    while(charge/SOURCE_KV_BLOCK_TOKENS>model->free_blocks && model->kv_table.allocated &&
          model->kv_chunks<source_kv_chunk_limit(model)) {
        int grown=source_kv_resize(model,model->kv_chunks+1);if(grown)return grown==-ENOMEM?-ENOSPC:grown;
    }
    if(charge/SOURCE_KV_BLOCK_TOKENS>model->free_blocks)return -ENOSPC;
    int rc=source_request_allocate(model,owner,w->count,need);if(rc)return rc;
    /* Pop whole physical blocks, then expand only the Request's actual
     * token indices for both Program paths. No scan of other Requests and
     * no requirement that a logical sequence occupy contiguous blocks. */
    for(u32 p=0;p<need;p+=SOURCE_KV_BLOCK_TOKENS) {
        u32 block=model->free_block;
        model->free_block=model->kv_blocks[block].next;model->free_blocks--;
        model->kv_blocks[block]=(struct source_kv_block){.refs=1};model->kv_chunk_used[source_kv_block_chunk(model,block)]++;
        u32 base=1+(block-1)*SOURCE_KV_BLOCK_TOKENS;
        for(u32 j=0;j<min_t(u32,SOURCE_KV_BLOCK_TOKENS,need-p);j++)model->slot[owner][p+j]=base+j;
    }
    model->credits[owner]=need;model->reserved_slots+=charge;
    memcpy(model->prompt[owner],prompt,w->count*4);model->owners[owner]=w->request;
    model->positions[owner]=0;return 0;
}
static int source_kv_validate(struct source_instance *model,const u32 *slots,u32 need) {
    if(need && !slots)return -EINVAL;
        for(u32 i=0;i<need;i+=SOURCE_KV_BLOCK_TOKENS) {
            u32 slot=slots[i];
            if(!slot || slot>=source_kv_slots(model) || (slot-1)%SOURCE_KV_BLOCK_TOKENS ||
               !model->kv_blocks[1+(slot-1)/SOURCE_KV_BLOCK_TOKENS].refs)return -EINVAL;
        }
    return 0;
}
static void source_kv_put(struct source_instance *model,const u32 *slots,u32 need) {
        /* Reverse insertion keeps a released chain in logical block order.
         * Fences above cover every write before the final reference drops. */
        for(u32 blocks=source_kv_charge(need)/SOURCE_KV_BLOCK_TOKENS;blocks;blocks--) {
            u32 block=1+(slots[(blocks-1)*SOURCE_KV_BLOCK_TOKENS]-1)/SOURCE_KV_BLOCK_TOKENS;
            if(!--model->kv_blocks[block].refs) {
                model->kv_blocks[block].next=model->free_block;model->free_block=block;model->free_blocks++;
                model->kv_chunk_used[source_kv_block_chunk(model,block)]--;
                model->reserved_slots-=SOURCE_KV_BLOCK_TOKENS;
            }
        }
}
static int source_release(struct source_instance *model,const struct mos_work *w) {
    unsigned owner=w->handle.slot;
    if(owner>=SOURCE_OWNERS || model->owners[owner]!=w->request)return -EINVAL;
    if(model->step_queued)
        for(unsigned i=0;i<model->count;i++)
            if(model->work[i].handle.slot==owner)return -EBUSY;
    u32 need=model->credits[owner];
    if(need) {
        int rc=source_kv_validate(model,model->slot[owner],need);if(rc)return rc;
        source_kv_put(model,model->slot[owner],need);model->credits[owner]=0;
    }
    /* If RAM retirement fails, keep its object and owner so retry cannot
     * double-release the already fenced physical KV cells. */
    int rc=source_request_drop(model,owner);if(rc)return rc;
    model->owners[owner]=model->positions[owner]=0;
    for(unsigned i=0;i<SOURCE_OWNERS;i++)if(model->owners[i])return 0;
    /* Idle: give chunks back down to the idle reserve (prefix blocks stay). */
    return source_kv_resize(model,SOURCE_KV_IDLE_CHUNKS);
}
/* The framework owns prefix keys and sharing scopes. This provider owns
 * immutable physical block references behind its Reserve/Publish/Restore/
 * Release contract. The framework's reserved metadata owner holds only the
 * cache's actual index metadata, never another model or a copied KV arena. */
static int source_prefix(struct source_instance *model,u32 op,const struct mos_work *w) {
    /* This adapter composes monolithic vLLM prefills. Do not publish a
     * cached-prefix capability until its incremental metadata path exists. */
    if(source_image_for(model)->program_family)return -EOPNOTSUPP;
    if(!model->live || (model->retained && op!=3) || model->pending || model->step_queued || model->placement_queued)return -EBUSY;
    if(!w || w->handle.slot>=SOURCE_OWNERS)return -EINVAL;
    u32 owner=w->handle.slot;
    if(op==0) {
        if(model->prefix_owner || model->owners[owner] || !w->request || !w->count || w->count>=source_layout_for(model)->sequence)return -EINVAL;
        int rc=source_request_allocate(model,owner,0,w->count);if(rc)return rc;
        model->owners[owner]=w->request;model->prefix_owner=owner+1;model->prefix_tokens=w->count;return 0;
    }
    if(!model->prefix_owner)return -EINVAL;
    u32 cache=model->prefix_owner-1,tokens=model->prefix_tokens;
    if(op==3) {
        if(owner!=cache || model->owners[cache]!=w->request)return -EINVAL;
        int rc=source_release(model,w);if(rc)return rc;
        model->prefix_owner=model->prefix_tokens=0;return 0;
    }
    if(owner>=SOURCE_REQUESTS || owner==cache || model->owners[owner]!=w->request || model->credits[owner]<tokens)return -EINVAL;
    int rc=source_kv_validate(model,model->slot[owner],tokens);if(rc)return rc;
    rc=source_kv_validate(model,model->slot[cache],model->credits[cache]);if(rc)return rc;
    if(op==1) {
        if(model->positions[owner]<tokens)return -EBUSY;
        /* Acquire the new references before releasing the old entry. Older
         * readers retain their own references, even across key replacement. */
        for(u32 p=0;p<tokens;p+=SOURCE_KV_BLOCK_TOKENS)
            model->kv_blocks[1+(model->slot[owner][p]-1)/SOURCE_KV_BLOCK_TOKENS].refs++;
        source_kv_put(model,model->slot[cache],model->credits[cache]);
        memcpy(model->slot[cache],model->slot[owner],tokens*sizeof(u32));
        model->credits[cache]=tokens;return 0;
    }
    if(op!=2 || model->credits[cache]!=tokens || w->position!=tokens || w->count<=tokens)return -EINVAL;
    u32 full=tokens/SOURCE_KV_BLOCK_TOKENS*SOURCE_KV_BLOCK_TOKENS,tail=tokens-full;
    if(tail) {
        /* Only the complete immutable blocks alias. A partial block's prefix
         * is copied into the reader's own suffix block, so later writers
         * never share a mutable cell. One-time restore copies retain the
         * normal device fences and channel lease. */
        rc=source_take_channel(model);if(rc)return rc;
        bool interleaved=model->input->program_family==1;
        u64 from=(u64)(model->slot[cache][full]-(interleaved?1:0))*source_layout_for(model)->cell_bytes*(interleaved?2:1);
        u64 to=(u64)(model->slot[owner][full]-(interleaved?1:0))*source_layout_for(model)->cell_bytes*(interleaved?2:1);
        for(u32 layer=0;layer<model->forward.layer_count;layer++) {
            const struct mos_native_layer *l=&model->forward.layers[layer];
            rc=source_copy_sync(model,l->k+from,l->k+to,tail*source_layout_for(model)->cell_bytes*(interleaved?2:1));if(rc)break;
            if(!interleaved){rc=source_copy_sync(model,l->v+from,l->v+to,tail*source_layout_for(model)->cell_bytes);if(rc)break;}
        }
        if(rc) {
            /* An accepted but uncertain copy still owns this Request. */
            if(model->pending){model->step_queued=true;model->count=1;model->work[0]=*w;}
            else {int drop=source_drop_channel(model);if(drop)return drop;}
            return rc;
        }
        rc=source_drop_channel(model);if(rc)return rc;
    }
    for(u32 p=0;p<full;p+=SOURCE_KV_BLOCK_TOKENS)
        model->kv_blocks[1+(model->slot[cache][p]-1)/SOURCE_KV_BLOCK_TOKENS].refs++;
    source_kv_put(model,model->slot[owner],full);
    memcpy(model->slot[owner],model->slot[cache],full*sizeof(u32));
    model->positions[owner]=tokens;return 0;
}
/* Decode rows riding in an extend Step take one row each; the prompts share
 * the remaining rows of the Image's row capacity. */
static int source_prefill_quantum(struct source_instance *model,u32 requested,u32 count,const struct mos_work *w) {
    if(!requested || !count || count>source_layout_for(model)->batch || model->step_queued)return -EINVAL;
    u32 prompts=0;
    for(unsigned i=0;i<count;i++)prompts+=w[i].position<w[i].count;
    if(!prompts)return -EINVAL;
    model->quantum=min_t(u32,requested,(source_layout_for(model)->rows-(count-prompts))/prompts);
    return model->quantum?model->quantum:-ENOSPC;
}
static int source_submit(struct source_instance *model,u32 phase,u32 count,const struct mos_work *w) {
    u64 begin=model->profiling?role_now_ns():0;
    if(!model->live || model->retained || model->placement_queued || model->step_queued)return -EBUSY;
    model->profile_step=false;
    if(!w || !count || count>source_layout_for(model)->batch || phase>1 || (!phase && !model->quantum))return -EINVAL;
    struct mos_native_forward *f=&model->forward;unsigned rows=0,decode_rows=0;bool seen[SOURCE_REQUESTS]={0};
    /* An extend Step (phase 0) also carries decode rows: one new token, the
     * last emitted one, each. They lead the Step and take decode attention;
     * the prompts' rows follow and take extend attention. last[] stays in
     * Work order. */
    for(unsigned i=0;i<count;i++)decode_rows+=w[i].position>=w[i].count;
    if(!phase && decode_rows==count)return -EINVAL;
    unsigned first[SOURCE_REQUESTS],decode_row=0,extend_row=phase?0:decode_rows;
    for(unsigned i=0;i<count;i++) {
        unsigned owner=w[i].handle.slot;
        bool decode=w[i].position>=w[i].count;
        if(owner>=SOURCE_REQUESTS || seen[owner] || model->owners[owner]!=w[i].request ||
           w[i].position!=model->positions[owner] || w[i].position>=source_layout_for(model)->sequence ||
           (phase && !decode) || (decode && w[i].token>=source_image_for(model)->vocab_size))return -EINVAL;
        seen[owner]=true;
        unsigned length=decode?1:min(w[i].count-w[i].position,model->quantum);
        if(length>source_layout_for(model)->rows-rows || length>source_layout_for(model)->sequence-w[i].position)return -ENOSPC;
        unsigned *next=decode?&decode_row:&extend_row;
        first[i]=*next;*next+=length;rows+=length;
        model->last[i]=first[i]+length-1;model->ends[i]=w[i].position+length;
        if(model->ends[i]>model->credits[owner])return -ENOSPC;
    }
    u64 *ids=source_meta_cpu(model,f->ids),*positions=source_meta_cpu(model,f->positions),*slots=source_meta_cpu(model,f->slots);
    u64 *indices=source_meta_cpu(model,f->indices);u32 *lengths=source_meta_cpu(model,f->lengths),*indptr=source_meta_cpu(model,f->indptr);
    u64 *qo=source_meta_cpu(model,f->qo);qo[0]=0;
    /* indptr: one entry per decode row, then one per extend Request. */
    unsigned index=0,extend=0,extend_base=decode_rows&&!phase?decode_rows+1:0;indptr[0]=0;
    f->max_extend=phase?1:0;
    for(unsigned i=0;i<count;i++) {
        unsigned owner=w[i].handle.slot,p=w[i].position,row=first[i];
        if(p<w[i].count)continue;
        if(!model->slot[owner][p])return -EINVAL;
        ids[row]=w[i].token;positions[row]=p;slots[row]=model->slot[owner][p];lengths[row]=p+1;
        for(unsigned t=0;t<=p;t++) {
            u32 slot=model->slot[owner][t];if(!slot)return -EINVAL;
            if(index>=source_layout_for(model)->index_capacity)return -ENOSPC;
            indices[index++]=slot;
        }
        indptr[row+1]=index;
    }
    for(unsigned i=0;i<count;i++) {
        unsigned owner=w[i].handle.slot;
        if(w[i].position>=w[i].count)continue;
        f->max_extend=max_t(u32,f->max_extend,model->ends[i]-w[i].position);
        indptr[extend_base+extend]=index;
        for(unsigned t=0;t<w[i].position;t++) {
            u32 slot=model->slot[owner][t];if(!slot)return -EINVAL;
            if(index>=source_layout_for(model)->index_capacity)return -ENOSPC;
            indices[index++]=slot;
        }
        indptr[extend_base+extend+1]=index;
        for(unsigned p=w[i].position,row=first[i];p<model->ends[i];p++,row++) {
            if(!model->slot[owner][p])return -EINVAL;
            ids[row]=model->prompt[owner][p];positions[row]=p;
            slots[row]=model->slot[owner][p];lengths[row]=p+1;
        }
        qo[extend+1]=qo[extend]+model->ends[i]-w[i].position;extend++;
    }
    int rc=source_take_channel(model);if(rc)return rc;
    rc=source_reset_stream(model);if(rc)return rc;
    f->rows=rows;f->outputs=count;f->phase=phase;f->decode_rows=phase?0:decode_rows;
    model->indices_used=index;model->indptr_used=phase?count+1:extend_base+extend+1;
    /* Reused upstream multi-CTA argmax counters are inputs, not completion
     * fences. Never clear them while a preceding Step can still write them. */
    memset(source_meta_cpu(model,f->counter_zero),0,4096);
    memcpy(model->work,w,count*sizeof(*w));model->count=count;
    /* Admission already reserves this Instance's active KV on the GPU.
     * A short Request does not release that reservation or park the Instance;
     * keep its KV resident instead of moving the entire pool before prefill.
     * Explicit drained placement Steps still demote and restore the objects. */
    if(begin)model->times[MOS_PROFILE_METADATA_NS]+=role_now_ns()-begin;
    model->wanted_tier=1;
    rc=source_move_next(model);
    if(rc<0) {
        pr_err("MODEL_STEP_COMPOSE_ERROR stage=placement status=%d rows=%u count=%u kv_bytes=%llu kv_tier=%u wanted_tier=%u free_ram=%llu\n",
            rc,rows,count,model->kv.bytes,model->kv.tier,model->wanted_tier,mos_role_memory_free_bytes());
        return rc;
    }
    if(rc>0){model->step_queued=true;return 0;}
    rc=source_compute_post(model);
    if(rc)pr_err("MODEL_STEP_COMPOSE_ERROR stage=forward status=%d rows=%u count=%u\n",rc,rows,count);
    if(!rc)model->step_queued=true;
    return rc;
}
static int source_poll(struct source_instance *model,u32 *out) {
    if(model->move_stage) {
        int moved=source_move_poll(model);if(moved<=0)return moved;
        moved=source_move_next(model);if(moved<0)return moved;if(moved>0)return 0;
        moved=source_compute_post(model);if(moved)return moved;
        return 0;
    }
    int rc=source_poll_stream(model);if(rc!=1)return rc;
    u64 *tokens=source_meta_cpu(model,model->forward.tokens);
    for(unsigned i=0;i<model->count;i++)if(tokens[i]>=source_image_for(model)->vocab_size)return -EIO;
    for(unsigned i=0;i<model->count;i++) {
        out[i]=tokens[i];unsigned owner=model->work[i].handle.slot;model->positions[owner]=model->ends[i];
    }
    if(model->profile_step) {
        u64 elapsed=role_now_ns()-model->posted_ns;
        u64 timestamp=((u64)source_signal(model)[3]<<32)|source_signal(model)[2];
        model->times[MOS_PROFILE_STEP_NS]+=elapsed;model->times[MOS_PROFILE_STEPS]++;
        model->times[model->forward.phase?MOS_PROFILE_DECODE_STEPS:MOS_PROFILE_PREFILL_STEPS]++;
        if(model->profile_timestamp && model->gpu_start &&
           timestamp>model->gpu_start && timestamp-model->gpu_start<=elapsed+1000000) {
            model->times[MOS_PROFILE_DEVICE_INTERVALS]++;model->times[MOS_PROFILE_DEVICE_NS]+=timestamp-model->gpu_start;
            model->times[model->forward.phase?MOS_PROFILE_DECODE_DEVICE_NS:MOS_PROFILE_PREFILL_DEVICE_NS]+=timestamp-model->gpu_start;
        } else model->times[MOS_PROFILE_INVALID_DEVICE_INTERVALS]++;
        if(model->kernel_times)source_kernel_times(model);
        model->profile_step=false;
    }
    model->step_queued=false;
    rc=source_drop_channel(model);return rc?rc:1;
}
/* Only allocated backing counts. In particular a chunked KV view reserves
 * a large VA while its physical pieces may all have been retired. */
static int source_storage_add(const struct source_object *o,u64 out[MOS_STORAGE_WORDS],u32 base) {
    if(!o->allocated)return 0;
    if(o->tier>1)return -EINVAL;
    out[base+o->tier]+=o->bytes;return 0;
}
static int source_storage_snapshot(struct source_instance *model,u64 out[MOS_STORAGE_WORDS]) {
    if(!model || !out || !model->live)return -ENODEV;
    if(model->pending || model->step_queued || model->placement_queued || model->move_stage || model->load_error)return -EBUSY;
    u64 values[MOS_STORAGE_WORDS]={};values[MOS_STORAGE_OWNER]=model->storage_owner;
    values[MOS_STORAGE_KV_RESERVED_VA]=model->kv.bytes;
    values[MOS_STORAGE_KV_IDLE_VRAM]=model->kv_table.allocated?
        (u64)SOURCE_KV_IDLE_CHUNKS*2*model->input->layer_count*SOURCE_KV_CHUNK_BYTES:model->kv.bytes;
    int rc=source_storage_add(&model->weights,values,MOS_STORAGE_WEIGHTS_RAM);
    if(!rc)rc=source_storage_add(&model->scratch,values,MOS_STORAGE_WORK_RAM);
    if(!rc)rc=source_storage_add(&model->local,values,MOS_STORAGE_WORK_RAM);
    if(!rc)rc=source_storage_add(&model->frames,values,MOS_STORAGE_FRAMES_RAM);
    if(rc)return rc;
    if(model->kv_table.allocated) {
        for(u32 chunk=0;chunk<model->kv_chunks;chunk++) {
            const struct source_kv_piece *pieces=source_kv_pieces(model,chunk);
            for(u32 half=0;half<2*model->input->layer_count;half++) {
                u64 physical,bytes;u32 tier;
                rc=mos_role_object_location(pieces[half].id,&physical,&bytes,&tier);if(rc)return rc;
                if(tier>1)return -EINVAL;
                values[MOS_STORAGE_KV_RAM+tier]+=bytes;
            }
        }
    } else {rc=source_storage_add(&model->kv,values,MOS_STORAGE_KV_RAM);if(rc)return rc;}
    memcpy(out,values,sizeof(values));return 0;
}
/* Empty-batch lifecycle work. Active immutable weights stay hot; only an
 * explicitly drained parking Step demotes them through the shared Move/PTE
 * writer. No arithmetic or token completion is manufactured by this path. */
static int source_placement_post(struct source_instance *model,u32 resident,u64 step) {
    if(resident>1 || !model->live || !step)return -EINVAL;
    if(step<=model->placement_id)return -ESTALE;
    if(model->pending || model->step_queued || model->placement_queued || model->move_stage)return -EBUSY;
    for(unsigned i=0;i<ARRAY_SIZE(model->owners);i++)
        if(model->owners[i] && i+1!=model->prefix_owner)return -EBUSY;
    u32 cached=model->prefix_owner?source_kv_charge(model->credits[model->prefix_owner-1]):0;
    if(model->reserved_slots!=cached)return -EBUSY;
    if(!resident && model->prefix_owner) {
        u32 cache=model->prefix_owner-1;
        int rc=source_kv_validate(model,model->slot[cache],model->credits[cache]);if(rc)return rc;
        source_kv_put(model,model->slot[cache],model->credits[cache]);
        model->credits[cache]=model->positions[cache]=0;
    }
    u64 begin=role_now_ns();
    int rc=source_take_channel(model);if(rc)return rc;
    model->placement_begin=model->placement_at=begin;model->placement_phase=SOURCE_PLACEMENT_SUBMIT;
    model->placement_id=step;model->placement_target=resident;model->placement_queued=true;
    model->placement_cursor=model->placement_storage_phase=0;
    model->compiled.valid=model->frame_constants_ready=false;
    pr_info("M5_NATIVE_PLACEMENT_POST step=%llu resident=%u empty_batch=1 owners=0 weights_tier=%u owner=%llu\n",step,resident,model->weights.tier,model->storage_owner);
    const struct source_object *o=&model->weights;
    pr_info("M5_NATIVE_PLACEMENT_OBJECT step=%llu object=weights bytes=%llu initial=%u stable_va=%llx owner=%llu\n",
        step,o->bytes,o->tier,o->va,model->storage_owner);
    return 0;
}
/* Sequence working state is discarded when drained. Keep its VA and
 * dimensions, not its contents; immutable Programs remain in their tier.
 * Fresh frames are uploaded from the existing CPU staging on the next Step. */
static struct source_object *source_working_object(struct source_instance *model,u32 index) {
    struct source_object *objects[]={&model->kv,&model->scratch,&model->frames,&model->local};
    return index<ARRAY_SIZE(objects)?objects[index]:NULL;
}
static int source_working_poll(struct source_instance *model) {
    struct source_object *o=source_working_object(model,model->placement_cursor);
    if(!o)return 1;
    if(o==&model->kv && model->kv_table.allocated) {
        int rc=source_kv_resize(model,model->placement_target?SOURCE_KV_IDLE_CHUNKS:0);if(rc)return rc;
        model->placement_cursor++;return 0;
    }
    if(!o->bytes){model->placement_cursor++;return 0;}
    source_placement_phase(model,SOURCE_PLACEMENT_MAP);
    int rc;
    if(model->placement_storage_phase) {
        rc=mos_role_gpu_poll(o->map);if(rc!=1)return rc;
        if(model->placement_target) {
            rc=source_map_publish(model,o);if(rc)return rc;
        } else {
            o->mapped=false;
            rc=mos_role_object_free(o->id);if(rc)return rc;
            o->allocated=false;o->physical=0;
            o->resident.flags=0;o->resident.gpu_va=o->resident.ram_gpu_va=o->resident.cpu=0;o->resident.epoch++;
        }
        model->placement_storage_phase=0;model->placement_cursor++;return 0;
    }
    if(model->placement_target) {
        rc=source_backing(model,o,1,o==&model->frames?4:o==&model->kv?1:0,o->bytes);if(rc)return rc;
        rc=source_map_post(model,o,o->va);if(rc)return rc;
    } else {
        if(!o->allocated){model->placement_cursor++;return 0;}
        rc=mos_role_gpu_unmap(o->map);if(rc)return rc;
    }
    model->placement_storage_phase=1;return 0;
}
/* Preserve the backend error before the core maps a failed lifecycle Step
 * to quarantine. Error-only receipts have no polling/timing side effects. */
static int source_placement_failed(struct source_instance *model,const char *stage,int status) {
    const struct source_object *o=source_working_object(model,model->placement_cursor);
    pr_err("MODEL_PLACEMENT_ERROR key=%llu family=%u step=%llu resident=%u stage=%s status=%d cursor=%u storage_phase=%u move_stage=%u object_bytes=%llu object_map=%llu object_allocated=%u object_mapped=%u kv_table=%u kv_chunks=%u ce_lease=%llu free_ram=%llu largest_ram=%llu\n",
        model->input->key,model->input->program_family,model->placement_id,model->placement_target,
        stage,status,model->placement_cursor,model->placement_storage_phase,model->move_stage,
        o?o->bytes:0,o?o->map:0,o?o->allocated:0,o?o->mapped:0,model->kv_table.allocated,
        model->kv_chunks,model->ce_move.lease,mos_role_memory_free_bytes(),
        mos_role_memory_largest_ram_bytes(2ULL<<20));
    return status;
}
static int source_placement_poll(struct source_instance *model,u64 step) {
    if(!model->placement_queued || step!=model->placement_id)return -ESTALE;
    int storage=source_working_poll(model);
    if(storage!=1)return storage<0?source_placement_failed(model,"working",storage):storage;
    if(model->move_stage) {int rc=source_move_poll(model);if(rc!=1)return rc<0?source_placement_failed(model,"move_poll",rc):rc;}
    int rc=source_move_next(model);if(rc<0)return source_placement_failed(model,"move_post",rc);if(rc>0)return 0;
    source_placement_phase(model,SOURCE_PLACEMENT_READY);
    rc=source_drop_channel(model);if(rc)return rc;
    source_placement_phase(model,SOURCE_PLACEMENT_READY);
    model->times[model->placement_target?MOS_PROFILE_WAKE_NS:MOS_PROFILE_PARK_NS]+=model->placement_at-model->placement_begin;
    model->times[model->placement_target?MOS_PROFILE_WAKES:MOS_PROFILE_PARKS]++;
    model->retained=!model->placement_target;model->placement_queued=false;
    u64 physical_storage[MOS_STORAGE_WORDS]={0};int storage_status=source_storage_snapshot(model,physical_storage);
    pr_info("M5_NATIVE_PLACEMENT_PASS step=%llu resident=%u weights_tier=%u private_kv=%u kv_tier=%u copy_fenced=1 mmu_fenced=1 owner=%llu storage_status=%d kv_ram=%llu kv_vram=%llu work_ram=%llu work_vram=%llu frame_ram=%llu frame_vram=%llu\n",
        step,model->placement_target,model->weights.tier,model->kv.allocated,model->kv.tier,model->storage_owner,storage_status,
        physical_storage[MOS_STORAGE_KV_RAM],physical_storage[MOS_STORAGE_KV_VRAM],physical_storage[MOS_STORAGE_WORK_RAM],physical_storage[MOS_STORAGE_WORK_VRAM],
        physical_storage[MOS_STORAGE_FRAMES_RAM],physical_storage[MOS_STORAGE_FRAMES_VRAM]);
    return 1;
}
static int source_retire_object(struct source_object *o) {
    if(o->mapped) {int rc=mos_role_gpu_unmap(o->map);if(rc)return rc;
        rc=source_wait_map(o->map);if(rc)return rc;o->mapped=false;}
    if(o->allocated) {int rc=mos_role_object_free(o->id);if(rc)return rc;o->allocated=false;}
    return 0;
}
static int source_unload(struct source_instance *model) {
    if(model->pending || model->step_queued || model->placement_queued || model->move_stage || model->ce_move.lease || model->ce_load.lease || model->load_copy_active || model->move_op.active)return -EBUSY;
    for(unsigned i=0;i<ARRAY_SIZE(model->owners);i++)
        if(model->owners[i] && i+1!=model->prefix_owner)return -EBUSY;
    if(model->prefix_owner) {
        u32 cache=model->prefix_owner-1;
        struct mos_work w={.handle={.slot=cache},.request=model->owners[cache]};
        int rc=source_prefix(model,3,&w);if(rc)return rc;
    }
    int rc=source_drop_channel(model);if(rc)return rc;
    for(unsigned i=0;i<ARRAY_SIZE(model->request_data);i++) {
        rc=source_request_drop(model,i);if(rc)return rc;
    }
    rc=source_training_release(model);if(rc)return rc;
    struct source_object *objects[]={&model->image,&model->staging,&model->layer_storage,&model->local,&model->scratch,&model->kv,&model->metadata,&model->weights,&model->training_scratch,&model->training_readback,&model->training_tape,&model->training_gradient,&model->training_loss_workspace,&model->training_labels,&model->training_hidden_gradient,&model->training_norm_inputs,&model->training_norm_gradient,&model->training_down_gradient,&model->training_silu_gradient,&model->training_gate_up_gradient};
    if(model->kv_table.allocated) {
        rc=source_kv_resize(model,0);if(rc)return rc;
        model->kv.allocated=model->kv.mapped=false;
        rc=source_retire_object(&model->kv_table);if(rc)return rc;
    }
    for(unsigned i=0;i<ARRAY_SIZE(objects);i++){rc=source_hold_object(objects[i]);if(rc)return rc;}
    for(unsigned i=0;model->input && i<model->input->training_derivative_count;i++) {
        rc=source_hold_object(&model->training_derivatives[i]);if(rc)return rc;
        rc=source_hold_object(&model->training_workspaces[i]);if(rc)return rc;
    }
    for(unsigned i=SOURCE_PROGRAM_ROLES+2;i;i--){rc=source_hold_object(&model->program[i-1].object);if(rc)return rc;}
    rc=source_hold_object(&model->frames);if(rc)return rc;
    rc=source_hold_object(&model->frame_input);if(rc)return rc;
    rc=source_image_drop(model);if(rc)return rc;
    /* Keep the VA with the held VRAM Objects: a reload at new addresses would
     * build new page tables in VRAM every time (r8: the fifth reload ran out). */
    if(model->va_lease && !source_held_va.ticket)
        source_held_va=(typeof(source_held_va)){model->va_lease,model->va_base,model->va_bytes};
    else if(model->va_lease){rc=mos_role_gpu_va_release(model->va_lease);if(rc)return rc;}
    /* Release shared banks only after every private mapping/VA fence too. */
    if(source_captured_owner==model)source_captured_owner=NULL;
    /* Name/origin/table pointers remain valid through every Program and
     * placement/VA teardown above. A partial teardown never frees them early. */
    rc=source_retire_object(&model->descriptor);if(rc)return rc;
    memset(model,0,sizeof(*model));return 0;
}

/* First forward is a diagnostic of the real owner graph, not an optimizer
 * update. The independent receipt outlives lifecycle reloads; mutable state
 * and all maps still belong to this Instance and retire normally. */
static int source_training_probe(struct source_instance *model) {
    if(!model->input->training_forward_ids)return 0;
    int rc=mos_native_training_receipt(NULL,0,model->input->training_derivatives,model->input->training_derivative_count,model->input->training_views,model->input->training_view_count);if(rc<0)return rc;
    /* Reload allocates the same activation Tensor as initial load. A retained
     * receipt skips compute, so retire its unused Tensor too before ready;
     * otherwise reload changes object accounting and parks extra VRAM. */
    if(rc)return source_training_retire_aux(model);
    if(!model->training_job.bound || model->pending || model->step_queued ||
       !model->training_readback.mapped || !model->training_scratch.mapped || !model->training_tape.mapped)return -EINVAL;
    struct mos_work work={.handle={.slot=0,.generation=1},.request=1,.count=64};
    rc=source_reserve_budget(model,&work,model->input->training_forward_ids,1);if(rc)return rc;
    model->quantum=64;model->training_forward=true;
    u64 training_begin=role_now_ns();
    rc=source_submit(model,0,1,&work);if(rc)return rc;
    u64 end=role_now_ns()+60ULL*1000000000;u32 output[SOURCE_REQUESTS];
    while((rc=source_poll(model,output))==0) {
        if(role_now_ns()>=end)return -ETIMEDOUT;role_pause();
    }
    if(rc!=1)return rc;
    pr_info("M7_TRAINING_STEP_TIME elapsed_ns=%llu input_rows=%u compute_fenced=1 readback_excluded=1\n",
        role_now_ns()-training_begin,work.count);
    model->training_forward=false;model->compiled.valid=false;
    rc=source_take_channel(model);if(rc)return rc;
    rc=source_copy_sync(model,model->forward.logits,model->training_readback.va,MOS_TRAINING_LOGITS_BYTES);if(rc)return rc;
    rc=source_copy_sync(model,model->training_tape.va,model->training_readback.va+MOS_TRAINING_LOGITS_BYTES,MOS_TRAINING_TAPE_BYTES);if(rc)return rc;
    if(model->training_loss_programs) {
        rc=source_copy_sync(model,model->training_gradient.va,
            model->training_readback.va+MOS_TRAINING_RECEIPT_BYTES,MOS_TRAINING_LOGITS_BYTES);if(rc)return rc;
    }
    if(model->training_head_program) {
        rc=source_copy_sync(model,model->training_hidden_gradient.va,
            model->training_readback.va+MOS_TRAINING_LOSS_RECEIPT_BYTES,MOS_TRAINING_HEAD_BYTES);if(rc)return rc;
        rc=source_copy_sync(model,model->training_norm_inputs.va,
            model->training_readback.va+MOS_TRAINING_HEAD_RECEIPT_BYTES,MOS_TRAINING_NORM_INPUTS_BYTES);if(rc)return rc;
    }
    if(model->training_norm_program) {
        rc=source_copy_sync(model,model->training_norm_gradient.va,
            model->training_readback.va+MOS_TRAINING_NORM_RECEIPT_BYTES,MOS_TRAINING_HEAD_BYTES);if(rc)return rc;
    }
    if(model->training_down_program) {
        rc=source_copy_sync(model,model->training_down_gradient.va,
            model->training_readback.va+MOS_TRAINING_FINAL_NORM_RECEIPT_BYTES,MOS_TRAINING_DOWN_GRADIENT_BYTES);if(rc)return rc;
        rc=source_copy_sync(model,model->forward.gate_up,
            model->training_readback.va+MOS_TRAINING_FINAL_NORM_RECEIPT_BYTES+MOS_TRAINING_DOWN_GRADIENT_BYTES,MOS_TRAINING_GATE_UP_BYTES);if(rc)return rc;
    }
    if(model->training_silu_program) {
        rc=source_copy_sync(model,model->training_silu_gradient.va,
            model->training_readback.va+MOS_TRAINING_DOWN_RECEIPT_BYTES,MOS_TRAINING_GATE_UP_BYTES);if(rc)return rc;
    }
    if(model->training_gate_up_program) {
        rc=source_copy_sync(model,model->training_gate_up_gradient.va,model->training_readback.va+MOS_TRAINING_SILU_RECEIPT_BYTES,MOS_TRAINING_HEAD_BYTES);if(rc)return rc;
        rc=source_copy_sync(model,model->training_norm_inputs.va+MOS_TRAINING_NORM_INPUTS_BYTES,model->training_readback.va+MOS_TRAINING_SILU_RECEIPT_BYTES+MOS_TRAINING_HEAD_BYTES,MOS_TRAINING_NORM_INPUTS_BYTES);if(rc)return rc;
    }
    u64 derivative_offset=MOS_TRAINING_GATE_UP_RECEIPT_BYTES;
    for(unsigned i=0;i<model->input->training_derivative_count;i++) {
        u64 bytes=model->input->training_derivatives[i].output_bytes;
        if(!bytes)continue;
        rc=source_copy_sync(model,model->training_derivatives[i].va,
            model->training_readback.va+derivative_offset,bytes);if(rc)return rc;
        derivative_offset+=bytes;
    }
    for(unsigned i=0;i<model->input->training_view_count;i++) {
        const struct mos_training_view *view=&model->input->training_views[i];
        u64 address;
        struct source_object *object=&model->scratch;
        switch(view->source) {
        case MOS_TRAINING_FORWARD_QKV:address=model->forward.qkv;break;
        case MOS_TRAINING_FORWARD_ATTENTION:address=model->forward.attention;break;
        case MOS_TRAINING_TAPE:object=&model->training_tape;address=object->va;break;
        default:return -EINVAL;
        }
        if(!object->mapped || address<object->va || address-object->va>object->bytes ||
           view->offset>object->bytes-(address-object->va) ||
           view->bytes>object->bytes-(address-object->va)-view->offset)return -EINVAL;
        address+=view->offset;
        rc=source_copy_sync(model,address,model->training_readback.va+derivative_offset,view->bytes);if(rc)return rc;
        derivative_offset+=view->bytes;
    }
    rc=source_drop_channel(model);if(rc)return rc;
    rc=source_release(model,&work);if(rc)return rc;
    rc=mos_native_training_receipt(role_va(model->training_readback.physical),source_training_receipt_bytes(model),model->input->training_derivatives,model->input->training_derivative_count,model->input->training_views,model->input->training_view_count);
    if(rc<0)return rc;
    bool updated=false;
    for(unsigned i=0;i<model->input->training_derivative_count;i++)updated|=model->input->training_derivatives[i].mutates;
    if(updated)for(unsigned i=0;i<model->input->training_parameter_count;i++)for(unsigned j=0;j<3;j++) {
        const struct source_object *object=&model->training_objects[i][j];
        pr_info("M7_TRAINING_STATE parameter=%u component=%u physical=%llx bytes=%llu compute_fenced=1\n",i,j,object->physical,object->bytes);
    }
    /* All submitted diagnostic derivative consumers have completed. Retire
     * their objects only after compute/readback and MMU fences; keep CPU receipts. */
    rc=source_training_retire_aux(model);if(rc)return rc;
    if(model->training_loss_programs)pr_info("M7_TRAINING_LOSS_GRADIENT_RETIRED programs=3 gradient_objects=1 compute_fenced=1 readback_fenced=1 mmu_fenced=1 full_backward=0 optimizer=0\n");
    if(model->training_head_program)pr_info("M7_TRAINING_HEAD_GRADIENT_RETIRED programs=1 gradient_objects=1 compute_fenced=1 readback_fenced=1 mmu_fenced=1 full_backward=0 optimizer=0\n");
    if(model->training_norm_program)pr_info("M7_TRAINING_FINAL_NORM_GRADIENT_RETIRED programs=1 gradient_objects=1 compute_fenced=1 readback_fenced=1 mmu_fenced=1 full_backward=0 optimizer=0\n");
    if(model->training_down_program)pr_info("M7_TRAINING_DOWN_GRADIENT_RETIRED programs=1 gradient_objects=1 compute_fenced=1 readback_fenced=1 mmu_fenced=1 full_backward=0 optimizer=0\n");
    if(model->training_silu_program)pr_info("M7_TRAINING_SILU_GRADIENT_RETIRED programs=1 gradient_objects=1 compute_fenced=1 readback_fenced=1 mmu_fenced=1 full_backward=0 optimizer=0\n");
    if(model->training_gate_up_program)pr_info("M7_TRAINING_GATE_UP_GRADIENT_RETIRED programs=1 gradient_objects=1 compute_fenced=1 readback_fenced=1 mmu_fenced=1 full_backward=0 optimizer=0\n");
    for(unsigned i=0;i<model->input->training_derivative_count;i++)if(model->input->training_derivatives[i].output_bytes)
        pr_info("M7_TRAINING_%s_GRADIENT_RETIRED programs=%u gradient_objects=1 compute_fenced=1 readback_fenced=1 mmu_fenced=1 full_backward=0 optimizer=0\n",model->input->training_derivatives[i].receipt,model->input->training_derivatives[i].launch_count);
    pr_info("M7_TRAINING_ACTIVATIONS_RETIRED layers=28 views=84 model_objects=1 mmu_fenced=1\n");
    pr_info("M7_TRAINING_FORWARD_PASS rows=64 causal_requests=1 projections=56 initial_B_zero=%u compute_fenced=1 backward=%u optimizer=%u reference_step=%u\n",model->input->training_step==0?1U:0U,model->input->training_derivative_count?1U:0U,updated?1U:0U,model->input->training_step);
    return 0;
}
