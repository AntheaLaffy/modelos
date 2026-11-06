/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_NATIVE_FORWARD_H
#define MODELOS_NATIVE_FORWARD_H
/* Source Qwen specializations; live bindings are owner-validated object VAs.
 * No addresses, frames or graph are stored in the semantic ModelImage. */
struct mos_native_layer {
    u64 input_norm,qkv_weight,q_norm,k_norm,k,v,output_weight,post_norm,gate_up_weight,down_weight;
};
struct mos_native_attention_step {
    u32 kv_lengths[64],decode_blocks_per_sm,merge_blocks_per_sm;
    u64 integer,prefix_integer,qo,indices,last,prefix_output,new_lse,prefix_lse;
};
struct mos_native_forward {
    u32 rows,outputs,down_splits,device_cores,max_sequences,metadata_shared,epsilon_bits,reserved,phase,max_extend;
    u64 kv_slots;
    u64 ids,positions,slots,lengths,indptr,indices,splits,uneven;
    u64 residual,hidden,qkv,attention,gate_up,activation,mid,lse;
    u64 partial,selected,logits,tokens,embedding,rope,final_norm,head,logits_f32,counters,counter_zero,qo;
    struct mos_native_layer layers[28];
    struct mos_native_attention_step flashinfer;
};
enum mos_native_role { MOS_NATIVE_EMBEDDING_ROLE,MOS_NATIVE_RMS_ROLE,MOS_NATIVE_GEMM_ROLE,
    MOS_NATIVE_QK_ROLE,MOS_NATIVE_ROPE_ROLE,MOS_NATIVE_KV_ROLE,MOS_NATIVE_ATTN1_ROLE,
    MOS_NATIVE_ATTN2_ROLE,MOS_NATIVE_ADD_RMS_ROLE,MOS_NATIVE_SILU_ROLE,MOS_NATIVE_SPLITK_ROLE,
    MOS_NATIVE_METADATA_ROLE,MOS_NATIVE_ARGMAX_ROLE,MOS_NATIVE_CAST_ROLE,MOS_NATIVE_PREFILL_ROLE,
    MOS_NATIVE_PREFILL_QKV_ROLE,MOS_NATIVE_PREFILL_OUTPUT_ROLE,MOS_NATIVE_PREFILL_GATE_UP_ROLE,MOS_NATIVE_PREFILL_DOWN_ROLE,
    MOS_NATIVE_GEMV_ROLE,MOS_NATIVE_WMMA32_K128_ROLE,MOS_NATIVE_WMMA32_K64_ROLE,MOS_NATIVE_WMMA16_STAGE1_ROLE,
    MOS_NATIVE_T64_K32_S6_ROLE,MOS_NATIVE_T128X64_K64_ROLE,MOS_NATIVE_T128X64_K32_ROLE,MOS_NATIVE_T64X128_K64_ROLE,MOS_NATIVE_T128X256_K32_ROLE,
    MOS_NATIVE_FI_RAGGED16_ROLE,MOS_NATIVE_FI_RAGGED64_ROLE,MOS_NATIVE_FI_RAGGED128_ROLE,
    MOS_NATIVE_FI_PAGED16_ROLE,MOS_NATIVE_FI_PAGED64_ROLE,MOS_NATIVE_FI_PAGED128_ROLE,
    MOS_NATIVE_FI_DECODE_ROLE,MOS_NATIVE_FI_REDUCE_ROLE,MOS_NATIVE_FI_MERGE_ROLE };
struct mos_native_model_op {
    u32 kind,role,grid[3],block[3],shared,parameter_bytes;
    u64 source,destination;
    u32 copy_bytes,reserved;
    u8 parameters[1064];
};
/* kind2 stages copy_bytes of parameters to an owner-held RAM metadata VA.
 * It never posts GPU work. Every failure still discards the entire round.
 * emit copies each borrowed record into private round staging. A nonzero
 * return from either emit or builder means discard ALL staged Ops; never
 * publish a partial Step. Copies, kernels and every dependency must retain
 * their mapped objects through the actual final GPU release. */
int mos_native_model_forward(const struct mos_native_forward *,const u32 *,size_t,
                            void *,int (*emit)(void *,const struct mos_native_model_op *));
#endif
