/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_NATIVE_VLLM_V1_H
#define MODELOS_NATIVE_VLLM_V1_H
/* Include after owner u8/u32/u64/size_t definitions. Explicit independent ABI;
 * never cast an old mos_native_forward or a separate-K/V Image into this. */
#define MOS_VLLM8B_ABI_V1 1U
#define MOS_VLLM8B_CALL_ABI_V2 2U
struct mos_vllm_dimensions {u32 hidden,query,kv,intermediate,vocabulary;};
struct mos_vllm8b_layer_v1 {
    u64 input_norm,qkv_weight,q_norm,k_norm,output_weight,post_norm,gate_up_weight,down_weight;
    u64 cache; /* BF16 [blocks,16,8,2,128], interleaved K/V. */
};
struct mos_vllm8b_step_v1 {
    u32 version,structure_bytes,phase,rows; /* phase0 decode1/16; phase1 total fresh rows */
    /* version1 reserved={0,0}: single fresh prompt or decode.
     * version3 reserved={0,0}: single chunk after a fenced paged-KV prefix;
     * sequence length is absolute, rows is only the current query extent.
     * version2 reserved={16,0}:16 equal fresh prompts, total rows<=2048.
     * group_query becomes an owned16-row last-hidden gather output. */
    u32 device_sms,cache_blocks,reserved[2];
    u64 ids_i32,embedding,positions_i64,rope,slots_i64,k_scale,v_scale;
    u64 query_cu,key_cu,used_key,block_table;
    u64 residual_a,residual_b,normalized;
    u64 qkv,query,key,attention,projected,mlp_normalized,gate_up,activated,down;
    u64 group_query,group_output,lse,partial_output,partial_lse;
    u64 final_norm,head,logits,logits_f32,tokens,reduce_workspace,counters,counter_zero;
    const struct mos_vllm8b_layer_v1 *layers;
    size_t layer_count;
    void *arena;
    size_t arena_bytes;
    struct mos_vllm_dimensions dimensions;
};
struct mos_vllm8b_call_v2 {
    u32 version,structure_bytes,grid[3],block[3],dynamic_shared,parameter_bytes;
    u32 origin_bytes,entry_bytes;
    const u8 *origin,*entry,*parameters; /* borrowed, NOT null-terminated */
};
size_t mos_native_vllm8b_arena_bytes_v1(void);
size_t mos_native_vllm8b_arena_align_v1(void);
/* Owner holds complete stable input/layers, aligned PRIVATE arena and disjoint
 * destination. Input GPU IDs are i32; positions and slots are i64. Owner must
 * validate actual data contents/pages/zero source and retain every object.
 * Emit binds BOTH full module origin and entry and COPIES borrowed arguments into a
 * PRIVATE Program. Failure discards all staging. Arena is scratch; no output
 * write or visible calls on invalid deep input. Callback error propagates.
 * On success writes GPU token DESTINATION VA, not a token or completed fence.
 * No GPU publication, token read, KV/Request Commit or default routing occurs. */
int mos_native_vllm8b_compose_step_v2(const struct mos_vllm8b_step_v1 *,u64 *,void *,
    int (*emit)(void *,const struct mos_vllm8b_call_v2 *));
struct mos_vllm8b_sequence_v1 {
    u32 token_id,length; /* decode input token; length includes THIS new row */
    const u32 *pages;
    size_t page_count; /* initialized CPU entries, >=ceil(length/16), <=512 */
};
struct mos_vllm8b_metadata_v1 {
    u32 version,structure_bytes,phase,rows,cache_blocks,reserved;
    const struct mos_vllm8b_sequence_v1 *sequences;
    size_t sequence_count; /* v1 phase1:1; phase0:rows; v2 phase1:16 */
    const u32 *prefill_tokens;
    size_t prefill_count; /* phase1:rows packed in sequence order; phase0:0 */
    u8 *staging;
    size_t staging_bytes;
    u64 gpu_base,gpu_bytes,generation; /* separate mapped GPU object; owner Step epoch */
};
struct mos_vllm8b_metadata_views_v1 {
    u32 version,structure_bytes,phase,rows,cache_blocks,metadata_bytes;
    u64 gpu_base,generation,ids_i32,positions_i64,slots_i64,query_cu,key_cu,used_key,block_table;
};
/* CPU pointers/arrays stay initialized and immutable during preparation;
 * staging/views are exclusive and disjoint from each other and ALL inputs.
 * Readonly pages may be shared. Rejection leaves both payload/views unchanged.
 * Version2 fresh packed metadata uses reserved=16, matching Step version2.
 * Owner provides staging capacity (128KiB aperture for packed shapes),
 * retains writable-page/COW leases and orders visibility/transfer before GPU.
 * Success prepares bytes/views only. No GPU transfer, publication or Commit. */
int mos_native_vllm8b_prepare_metadata_v1(const struct mos_vllm8b_metadata_v1 *,
    struct mos_vllm8b_metadata_views_v1 *);
/* Validates the owner's expected generation, phase/rows/pool and exact offsets BEFORE
 * patching seven Step metadata VAs. Any failure leaves the whole Step unchanged.
 * Stable view/Step are separate CPU objects; mapping/payload leases stay live. */
int mos_native_vllm8b_bind_metadata_v1(struct mos_vllm8b_step_v1 *,
    const struct mos_vllm8b_metadata_views_v1 *,u64 expected_generation);
struct mos_native_prepared;
struct mos_vllm8b_loaded_v2 {
    u32 version,structure_bytes;
    u64 generation;
    u32 handle,max_dynamic_shared; /* handle belongs to this OWNER bank */
    const u8 *origin;
    u32 origin_bytes,entry_bytes;
    const u8 *entry;
    const struct mos_native_prepared *prepared;
};
struct mos_vllm8b_binding_v2 {
    u32 version,structure_bytes,handle,shared_bytes,local_bytes,reserved;
    u64 generation;
    const struct mos_native_prepared *prepared;
};
/* Bank contains only live, successfully loaded/linked ORIGINAL entries and
 * their actual Prepared templates; immutable ELF admission names the original module file.
 * Matches BOTH module origin+entry, checks exact parameter extent, dynamic shared,
 * launch limits and owner load generation. Handles/identities must be unique.
 * Output is disjoint from ALL stable CPU inputs and unchanged on any failure.
 * shared_bytes=actual ELF section+dynamic; QMD supplies minimum/alignment.
 * Owner retains code/constant/import/local/mapping leases through completion.
 * This lookup neither loads/resolves imports nor publishes/executes a Step. */
int mos_native_vllm8b_resolve_call_v2(const struct mos_vllm8b_call_v2 *,
    const struct mos_vllm8b_loaded_v2 *,size_t,u64 expected_load_generation,
    struct mos_vllm8b_binding_v2 *);
#endif
