/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_NATIVE_DESCRIPTOR_QWEN_H
#define MODELOS_NATIVE_DESCRIPTOR_QWEN_H
#include "native-descriptor.h"
/* This serving provider understands the Qwen3 named BF16 tensors. Structural
 * directory parsing alone is not admission to an original kernel's geometry.
 * Exact production entry/parameter/resource checking follows in the loader. */
static inline int mos_native_descriptor_shape(const struct mos_native_descriptor *d,
    const char *name,u64 rows,u64 columns,u32 dtype)
{
    if(rows>~0U || columns>~0U)return -22;
    for(u32 i=0;i<d->header.tensor_count;i++) {
        struct mos_native_tensor_source t;
        if(mos_native_descriptor_tensor(d,i,&t))return -22;
        if(!strcmp(t.name,name))return t.rows==rows && t.columns==columns && t.dtype==dtype?0:-22;
    }
    return -22;
}
static inline int mos_native_descriptor_qwen(const struct mos_native_descriptor *d)
{
    const struct mos_native_descriptor_header *h=&d->header;
    if((u64)h->tensor_count!=(u64)h->layers*8+4)return -22;
    if(mos_native_descriptor_shape(d,"model.embed_tokens.weight",h->vocab,h->hidden,0) ||
       mos_native_descriptor_shape(d,"lm_head.weight",h->vocab,h->hidden,0) ||
       mos_native_descriptor_shape(d,"model.norm.weight",1,h->hidden,0))return -22;
    for(u32 i=0;i<h->layers;i++) {
        char name[96];
#define MOS_QWEN_SHAPE(suffix,rows,columns) do { \
        snprintf(name,sizeof(name),"model.layers.%u." suffix,i); \
        if(mos_native_descriptor_shape(d,name,rows,columns,0))return -22; \
    } while(0)
        MOS_QWEN_SHAPE("input_layernorm.weight",1,h->hidden);
        MOS_QWEN_SHAPE("post_attention_layernorm.weight",1,h->hidden);
        MOS_QWEN_SHAPE("self_attn.q_norm.weight",1,h->head_dim);
        MOS_QWEN_SHAPE("self_attn.k_norm.weight",1,h->head_dim);
        MOS_QWEN_SHAPE("self_attn.o_proj.weight",h->hidden,(u64)h->query_heads*h->head_dim);
        MOS_QWEN_SHAPE("mlp.down_proj.weight",h->hidden,h->intermediate);
        MOS_QWEN_SHAPE("self_attn.qkv_proj.weight",((u64)h->query_heads+2ULL*h->kv_heads)*h->head_dim,h->hidden);
        MOS_QWEN_SHAPE("mlp.gate_up_proj.weight",2ULL*h->intermediate,h->hidden);
#undef MOS_QWEN_SHAPE
    }
    for(u32 i=0;i<h->tensor_count;i++) {
        struct mos_native_tensor_source t;
        if(mos_native_descriptor_tensor(d,i,&t))return -22;
        if(!strcmp(t.name,"rotary.cos_sin"))return t.rows>=h->sequence &&
            t.columns==h->head_dim && t.dtype==(h->family?0U:1U)?0:-22;
    }
    return -22;
}
#endif
