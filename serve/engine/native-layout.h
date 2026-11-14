/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_NATIVE_LAYOUT_H
#define MODELOS_NATIVE_LAYOUT_H
/* Fixed host storage capacities, independent of any selected checkpoint.
 * Actual GPU/metadata allocations and token strides use the loaded Image. */
#define SOURCE_FRAME_CAPACITY (512U*16U)
#define SOURCE_COMMAND_CAPACITY (SOURCE_FRAME_CAPACITY*30U*sizeof(u32))
/* Either composer may miss this bounded CPU preparation cache and compose
 * normally. vLLM reuse is restricted to a complete decode group with fresh
 * metadata; its full command arena remains runtime-sized frame_input. */
#define SOURCE_CACHE_WORDS (SOURCE_TRAINING_FRAMES*30U)
#define SOURCE_SLOT_CAPACITY (MOS_REQUEST_CAPACITY*1152U+1U)
#define SOURCE_CELL_CAPACITY 8192U
#define SOURCE_BLOCK_CAPACITY ((SOURCE_SLOT_CAPACITY-1)/16U)
#define SOURCE_CHUNK_CAPACITY ((SOURCE_SLOT_CAPACITY+(2097152U/SOURCE_CELL_CAPACITY)-1)/(2097152U/SOURCE_CELL_CAPACITY)+1)
struct source_layout {
    bool valid;
    u32 rows,sequence,batch,kv_slots,cell_bytes,chunk_tokens,frames,vllm_metadata;
    u64 kv_region,index_capacity,metadata_bytes,attn_bytes;
    u64 attn_indices,attn_splits,attn_uneven,input_ids,input_positions,input_slots,input_lengths,input_qo;
    u64 hidden_bytes,query_bytes,qkv_bytes,gate_bytes,activation_bytes,scratch_bytes;
};
/* Unbound sources have no geometry; activation derives it from the directory. */
static const struct source_layout source_bootstrap_layout={
};
/* ABI adapter for the owner. Geometry admission and byte arithmetic are Rust. */
struct mos_native_layout_geometry {
    u32 family,rows,sequence,batch,slots,layers,hidden,intermediate;
    u32 query_heads,kv_heads,head_dim,vocab,attention_maximum;
};
struct mos_native_layout_limits {u32 requests,frames,kernels,slots,cell_bytes,chunk_bytes;};
int mos_native_layout_derive(const struct mos_native_layout_geometry *,
    const struct mos_native_layout_limits *,struct source_layout *);
static inline int source_layout_derive(const struct source_image *in,struct source_layout *out) {
    if(!in || !out)return -EINVAL;
    const struct mos_native_layout_geometry geometry={
        in->program_family,in->rows,in->sequence,in->batch,in->kv_slots,
        in->layer_count,in->hidden_size,in->intermediate_size,in->query_heads,
        in->kv_heads,in->head_dim,in->vocab_size,in->attention_maximum};
    const struct mos_native_layout_limits limits={MOS_REQUEST_CAPACITY,SOURCE_FRAME_CAPACITY,
        SOURCE_KERNELS,SOURCE_SLOT_CAPACITY,SOURCE_CELL_CAPACITY,SOURCE_KV_CHUNK_BYTES};
    return mos_native_layout_derive(&geometry,&limits,out);
}
#endif
