/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_NATIVE_VLLM_V1_H
#define MODELOS_NATIVE_VLLM_V1_H
/* Include after owner u8/u32/u64/size_t definitions. Explicit independent ABI;
 * never cast an old mos_native_forward or a separate-K/V Image into this. */
#define MOS_VLLM8B_ABI_V1 1U
struct mos_vllm8b_layer_v1 {
    u64 input_norm,qkv_weight,q_norm,k_norm,output_weight,post_norm,gate_up_weight,down_weight;
    u64 cache; /* BF16 [blocks,16,8,2,128], interleaved K/V. */
};
struct mos_vllm8b_step_v1 {
    u32 version,structure_bytes,phase,rows; /* phase0 decode1/16; phase1 ONE128/2048 prompt */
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
};
struct mos_vllm8b_call_v1 {
    u32 version,structure_bytes,grid[3],block[3],dynamic_shared,parameter_bytes;
    u32 sha256_bytes,entry_bytes;
    const u8 *sha256,*entry,*parameters; /* borrowed, NOT null-terminated */
};
size_t mos_native_vllm8b_arena_bytes_v1(void);
size_t mos_native_vllm8b_arena_align_v1(void);
/* Owner holds complete stable input/layers, aligned PRIVATE arena and disjoint
 * destination. Input GPU IDs are i32; positions and slots are i64. Owner must
 * validate actual data contents/pages/zero source and retain every object.
 * Emit binds BOTH full SHA64 and entry and COPIES borrowed arguments into a
 * PRIVATE Program. Failure discards all staging. Arena is scratch; no output
 * write or visible calls on invalid deep input. Callback error propagates.
 * On success writes GPU token DESTINATION VA, not a token or completed fence.
 * No GPU publication, token read, KV/Request Commit or default routing occurs. */
int mos_native_vllm8b_compose_step_v1(const struct mos_vllm8b_step_v1 *,u64 *,void *,
    int (*emit)(void *,const struct mos_vllm8b_call_v1 *));
#endif
