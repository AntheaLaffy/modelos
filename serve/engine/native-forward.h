/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_NATIVE_FORWARD_H
#define MODELOS_NATIVE_FORWARD_H
/* Source Qwen specializations; live bindings are owner-validated object VAs.
 * No addresses, frames or graph are stored in the semantic ModelImage. */
struct mos_native_layer {
    u64 input_norm,qkv_weight,q_norm,k_norm,k,v,output_weight,post_norm,gate_up_weight,down_weight;
};
struct mos_native_forward {
    u32 rows,outputs,down_splits,device_cores,max_sequences,metadata_shared,epsilon_bits,attention_maximum,phase,max_extend;
    u64 kv_slots;
    u64 ids,positions,slots,lengths,indptr,indices,splits,uneven;
    u64 residual,hidden,qkv,attention,gate_up,activation,mid,lse;
    u64 partial,selected,logits,tokens,embedding,rope,final_norm,head,logits_f32,counters,counter_zero,qo;
    u32 layer_count,hidden_size,intermediate_size,query_heads,kv_heads,head_dim,vocab_size,decode_rows;
    /* Which argument layout this Image's norm programs take. 0 = the
     * FlashInfer CuTe norm kernels a retained Image carries; 1 = the
     * vendored upstream SGLang rmsnorm/fused_add_rmsnorm sources. */
    u32 norm_abi;
    struct mos_native_layer *layers;
};
/* Fixed rank8/alpha16. Owner-held padded A[128,1024], B[width,128].
 * All operands remain leased through the final GPU fence; compiled rows=64.
 * New entry below leaves the serving Forward descriptor and entry unchanged. */
struct mos_native_lora_layer { u64 a_q,b_q,a_v,b_v; };
struct mos_native_lora {
    u64 partial,z,delta;
    struct mos_native_lora_layer layers[28];
};
struct mos_native_saved_activation {u64 offset,bytes;};
struct mos_native_layer_tape {
    u64 layer_bytes;
    struct mos_native_saved_activation input_hidden,input_residual,post_hidden,post_residual,gate_up,rotated_qkv,attention;
};
struct mos_native_lora_tape {u64 address,bytes,final_inputs,qkv_layer_bytes;struct mos_native_layer_tape saved;};
enum mos_native_role { MOS_NATIVE_EMBEDDING_ROLE,MOS_NATIVE_RMS_ROLE,MOS_NATIVE_GEMM_ROLE,
    MOS_NATIVE_QK_ROLE,MOS_NATIVE_ROPE_ROLE,MOS_NATIVE_KV_ROLE,MOS_NATIVE_ATTN1_ROLE,
    MOS_NATIVE_ATTN2_ROLE,MOS_NATIVE_ADD_RMS_ROLE,MOS_NATIVE_SILU_ROLE,MOS_NATIVE_SPLITK_ROLE,
    MOS_NATIVE_METADATA_ROLE,MOS_NATIVE_ARGMAX_ROLE,MOS_NATIVE_CAST_ROLE,MOS_NATIVE_PREFILL_ROLE,
    MOS_NATIVE_PREFILL_QKV_ROLE,MOS_NATIVE_PREFILL_OUTPUT_ROLE,MOS_NATIVE_PREFILL_GATE_UP_ROLE,MOS_NATIVE_PREFILL_DOWN_ROLE,
    MOS_NATIVE_GEMV_ROLE,MOS_NATIVE_WMMA32_K128_ROLE,MOS_NATIVE_WMMA32_K64_ROLE,MOS_NATIVE_WMMA16_STAGE1_ROLE,
    MOS_NATIVE_T64_K32_S6_ROLE,MOS_NATIVE_T128X64_K64_ROLE,MOS_NATIVE_T128X64_K32_ROLE,MOS_NATIVE_T64X128_K64_ROLE,MOS_NATIVE_T128X256_K32_ROLE,MOS_NATIVE_LORA_ADD_Q_ROLE,MOS_NATIVE_LORA_ADD_V_ROLE,MOS_NATIVE_T64X256_K32_ROLE,MOS_NATIVE_UNSPLIT_OUTPUT_ROLE,MOS_NATIVE_UNSPLIT_DOWN_ROLE,MOS_NATIVE_LOSS_PARTIAL_ROLE,MOS_NATIVE_LOSS_REDUCE_ROLE,MOS_NATIVE_LOSS_GRADIENT_ROLE,MOS_NATIVE_UNSPLIT_QKV_ROLE,MOS_NATIVE_UNSPLIT_GATE_UP_ROLE,MOS_NATIVE_HEAD_GRADIENT_ROLE,MOS_NATIVE_FINAL_NORM_GRADIENT_ROLE,MOS_NATIVE_MLP_DOWN_GRADIENT_ROLE,MOS_NATIVE_SILU_GRADIENT_ROLE,MOS_NATIVE_GATE_UP_GRADIENT_ROLE };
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
int mos_native_model_forward_image(const struct mos_native_forward *,const u32 *,size_t,
                            void *,int (*emit)(void *,const struct mos_native_model_op *));
/* outputs is selected logits, while forward.outputs is causal Request count.
 * Programs include lora_add_q/v from the stock-qualified TorchInductor binaries. */
int mos_native_model_lora_forward_image(const struct mos_native_forward *,const struct mos_native_lora *,
                                 const u32 *,size_t,void *,int (*emit)(void *,const struct mos_native_model_op *));
/* Activation storage is an owner-allocated Tensor; same private staging and
 * fence contract. Existing forward descriptors and entries remain unchanged. */
int mos_native_model_lora_tape_forward_image(const struct mos_native_forward *,const struct mos_native_lora *,
    const struct mos_native_lora_tape *,const u32 *,size_t,void *,int (*emit)(void *,const struct mos_native_model_op *));
struct mos_native_loss_gradient {u64 logits,labels,gradient,workspace;};
int mos_native_training_loss_gradient(const struct mos_native_loss_gradient *,void *,
    int (*emit)(void *,const struct mos_native_model_op *));
struct mos_native_head_gradient {u64 loss_gradient,head_weight,hidden_gradient;};
int mos_native_training_head_gradient(const struct mos_native_head_gradient *,void *,
    int (*emit)(void *,const struct mos_native_model_op *));
struct mos_native_norm_gradient {u64 hidden_gradient,inputs,norm_weight,gradient;};
int mos_native_training_norm_gradient(const struct mos_native_norm_gradient *,void *,
    int (*emit)(void *,const struct mos_native_model_op *));
struct mos_native_down_gradient {u64 upstream,weight,gradient;};
int mos_native_training_down_gradient(const struct mos_native_down_gradient *,void *,
    int (*emit)(void *,const struct mos_native_model_op *));
struct mos_native_silu_gradient {u64 upstream,gate_up,gradient;};
int mos_native_training_silu_gradient(const struct mos_native_silu_gradient *,void *,
    int (*emit)(void *,const struct mos_native_model_op *));
struct mos_native_gate_up_gradient {u64 upstream,weight,gradient;};
int mos_native_training_gate_up_gradient(const struct mos_native_gate_up_gradient *,void *,
    int (*emit)(void *,const struct mos_native_model_op *));
#endif
