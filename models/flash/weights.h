/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_FLASH_WEIGHTS_H
#define MODELOS_FLASH_WEIGHTS_H
/* Stable role identifiers; every model fact is read from the Image. */
struct mos_prefill_weight {u64 data,native;u32 ne0,ne1,type,reserved;};
enum mos_prefill_role {
 MOS_PREFILL_W_HC_ATTN_NORM,
 MOS_PREFILL_W_HC_ATTN_DOWN,
 MOS_PREFILL_W_HC_ATTN_UP,
 MOS_PREFILL_W_HC_ATTN_INJECT,
 MOS_PREFILL_W_HC_FFN_NORM,
 MOS_PREFILL_W_HC_FFN_DOWN,
 MOS_PREFILL_W_HC_FFN_UP,
 MOS_PREFILL_W_HC_FFN_INJECT,
 MOS_PREFILL_W_ATTN_QKV,
 MOS_PREFILL_W_ATTN_GATE,
 MOS_PREFILL_W_SSM_OUT,
 MOS_PREFILL_W_SSM_ALPHA,
 MOS_PREFILL_W_SSM_BETA,
 MOS_PREFILL_W_SSM_CONV1D,
 MOS_PREFILL_W_SSM_NORM,
 MOS_PREFILL_W_SSM_DT_BIAS,
 MOS_PREFILL_W_SSM_A,
 MOS_PREFILL_W_ATTN_Q,
 MOS_PREFILL_W_ATTN_K,
 MOS_PREFILL_W_ATTN_V,
 MOS_PREFILL_W_ATTN_OUTPUT,
 MOS_PREFILL_W_ATTN_Q_NORM,
 MOS_PREFILL_W_ATTN_K_NORM,
 MOS_PREFILL_W_INDEXER_K_PROJ,
 MOS_PREFILL_W_INDEXER_Q_PROJ,
 MOS_PREFILL_W_INDEXER_K_NORM,
 MOS_PREFILL_W_INDEXER_Q_NORM,
 MOS_PREFILL_W_FFN_GATE_INP,
 MOS_PREFILL_W_FFN_GATE_INP_SHEXP,
 MOS_PREFILL_W_FFN_GATE_SHEXP,
 MOS_PREFILL_W_FFN_UP_SHEXP,
 MOS_PREFILL_W_FFN_DOWN_SHEXP,
 MOS_PREFILL_W_PLE_KEY,
 MOS_PREFILL_W_PLE_VALUE,
 MOS_PREFILL_W_PLE_NORM_KEY,
 MOS_PREFILL_W_PLE_NORM_QUERY,
 MOS_PREFILL_W_PLE_NORM_CONV,
 MOS_PREFILL_ROLES
};
enum mos_prefill_global {
 MOS_PREFILL_G_TOKEN_EMBD,
 MOS_PREFILL_G_OUTPUT_HC_NORM,
 MOS_PREFILL_G_OUTPUT_HC_DOWN,
 MOS_PREFILL_G_OUTPUT_HC_UP,
 MOS_PREFILL_GLOBALS
};
struct mos_prefill_geometry {
 u32 layers;
 u32 n;
 u32 hc;
 u32 lr;
 u32 s;
 u32 hk;
 u32 hv;
 u32 zv;
 u32 conv;
 u32 experts;
 u32 top_k;
 u32 ff;
 u32 heads;
 u32 kv_heads;
 u32 head_dim;
 u32 idx_heads;
 u32 idx_dim;
 u32 idx_top_k;
 u32 attention_interval;
 u32 rope_dims;
 float eps,rope_base;u32 ple_scale,attn_scale;
};
struct mos_prefill_source {u32 layer,role;u8 key[16];};
struct mos_prefill_block {u32 type,elements,bytes;};
/* Original rotary execution operands. Scalar fields retain their raw bits. */
struct mos_flash_rotary {
 u32 theta_scale,freq_scale,corr_low,corr_high,ext_factor,attn_factor,max_pos,reserved;
 u64 mrope,cos,sin;
};
/* Execution-only operands; running state addresses/strides stay in Memory. */
struct mos_flash_state_operands {
 struct mos_flash_rotary rotary;
 u64 gdn_conv_offset,ple_conv;
};
struct mos_flash_weights {
 const struct mos_prefill_geometry *geometry;
 const struct mos_prefill_weight *tensor,*global;
 const struct mos_prefill_source *source;const struct mos_prefill_block *blocks;
 const struct mos_flash_state_operands *state;
 u32 sources,block_count;
};
#endif
