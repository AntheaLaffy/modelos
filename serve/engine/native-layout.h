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
/* Legacy bootstrap compatibility only; actual v3 bindings derive the same
 * fields below from their directory before any geometry-dependent storage. */
static const struct source_layout source_bootstrap_layout={
#ifndef MOS_NATIVE_RUNTIME_ONLY
    .valid=true,.rows=SOURCE_ROWS,.sequence=SOURCE_SEQUENCE,.batch=MOS_NATIVE_BATCH,
    .kv_slots=SOURCE_KV_SLOTS,.cell_bytes=MOS_NATIVE_KV_CELL_BYTES,
    .chunk_tokens=SOURCE_KV_CHUNK_TOKENS,.frames=SOURCE_FRAMES,.vllm_metadata=SOURCE_VLLM_METADATA,
    .kv_region=SOURCE_KV_REGION,.index_capacity=SOURCE_INDEX_CAPACITY,.metadata_bytes=SOURCE_METADATA_BYTES,
    .attn_bytes=SOURCE_ATTN_BYTES,.attn_indices=SOURCE_ATTN_INDICES,.attn_splits=SOURCE_ATTN_SPLITS,
    .attn_uneven=SOURCE_ATTN_UNEVEN,.input_ids=SOURCE_INPUT_IDS,.input_positions=SOURCE_INPUT_POSITIONS,
    .input_slots=SOURCE_INPUT_SLOTS,.input_lengths=SOURCE_INPUT_LENGTHS,.input_qo=SOURCE_INPUT_QO,
    .hidden_bytes=SOURCE_HIDDEN_BYTES,.query_bytes=SOURCE_QUERY_BYTES,.qkv_bytes=SOURCE_QKV_BYTES,
    .gate_bytes=SOURCE_GATE_BYTES,.activation_bytes=SOURCE_ACTIVATION_BYTES,.scratch_bytes=SOURCE_SCRATCH_BYTES,
#endif
};
static inline int source_layout_derive(const struct source_image *in,struct source_layout *out) {
    if(!in || !out)return -EINVAL;
    if(in->program_family>1)return -EOPNOTSUPP;
    u32 rows=in->rows,sequence=in->sequence,batch=in->batch,slots=in->kv_slots;
#ifndef MOS_NATIVE_RUNTIME_ONLY
    /* Only the explicitly retained v2 descriptor path has defaults. */
    if(!rows)rows=SOURCE_ROWS;if(!sequence)sequence=SOURCE_SEQUENCE;
    if(!batch)batch=MOS_NATIVE_BATCH;if(!slots)slots=SOURCE_KV_SLOTS;
#endif
    if(!rows || rows>8192 || sequence<2 || sequence>8192 || !batch || batch>MOS_REQUEST_CAPACITY || rows<batch ||
       slots<17 || slots>SOURCE_SLOT_CAPACITY || (slots-1)%16 ||
       !in->layer_count || in->layer_count>=SOURCE_FRAME_CAPACITY/SOURCE_KERNELS ||
       !in->hidden_size || in->hidden_size>~0U/2 || !in->intermediate_size || in->intermediate_size>~0U/4 ||
       !in->query_heads || !in->kv_heads || in->query_heads%in->kv_heads || !in->head_dim || !in->vocab_size)return -EOPNOTSUPP;
    u64 query=(u64)in->query_heads*in->head_dim,kv=(u64)in->kv_heads*in->head_dim;
    if(query>~0U/2 || kv>SOURCE_CELL_CAPACITY/2 || ((query+2*kv)*2)>~0U ||
       SOURCE_KV_CHUNK_BYTES%(kv*2))return -EOPNOTSUPP;
    /* This is the existing original 8B host ABI, not another model's shape. */
    if(in->program_family && (rows>2048 || in->layer_count!=36 || in->hidden_size!=4096 ||
       in->intermediate_size!=12288 || in->query_heads!=32 || in->kv_heads!=8 ||
       in->head_dim!=128 || in->vocab_size!=151936 || in->attention_maximum!=32 || batch>16))return -EOPNOTSUPP;
    struct source_layout l={.valid=true,.rows=rows,.sequence=sequence,.batch=batch,.kv_slots=slots,
        .cell_bytes=(u32)(kv*2),.chunk_tokens=(u32)(SOURCE_KV_CHUNK_BYTES/(kv*2)),
        .frames=in->program_family?SOURCE_FRAME_CAPACITY:(in->layer_count+1)*SOURCE_KERNELS,
        .vllm_metadata=in->program_family?16U*65536U:0U};
    l.kv_region=ALIGN((u64)slots*l.cell_bytes,SOURCE_KV_CHUNK_BYTES);
    l.index_capacity=(u64)SOURCE_REQUESTS*sequence;
    l.metadata_bytes=l.index_capacity*8+(u64)rows*128+65536+l.vllm_metadata;
    l.attn_indices=4096;l.attn_splits=l.attn_indices+l.index_capacity*8;
    l.attn_uneven=l.attn_splits+4096;l.input_ids=l.attn_uneven+4096;
    l.input_positions=l.input_ids+(u64)rows*8;l.input_slots=l.input_positions+(u64)rows*8;
    l.input_lengths=l.input_slots+(u64)rows*8;l.input_qo=l.input_lengths+(u64)rows*4;
    l.attn_bytes=l.input_qo+4096;
    l.hidden_bytes=(u64)in->hidden_size*2;l.query_bytes=query*2;l.qkv_bytes=(query+2*kv)*2;
    l.gate_bytes=(u64)in->intermediate_size*4;l.activation_bytes=(u64)in->intermediate_size*2;
    u64 extra=in->program_family?(u64)rows*(4*l.hidden_bytes+l.query_bytes+l.cell_bytes)+(16ULL<<20):0;
    l.scratch_bytes=ALIGN((u64)rows*(2*l.hidden_bytes+l.qkv_bytes+l.query_bytes+l.gate_bytes+
        l.activation_bytes+(u64)in->hidden_size*16)+(u64)SOURCE_REQUESTS*(query*32+
        (u64)in->query_heads*32+l.hidden_bytes+(u64)in->vocab_size*6)+l.attn_bytes+65536+extra,SOURCE_KV_CHUNK_BYTES);
    *out=l;return 0;
}
#endif
