/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_FLASH_PROMPT_H
#define MODELOS_FLASH_PROMPT_H
#include "weights.h"
/* Stable architecture roles. Modules, names and all variable launch rows
 * belong to the activated Image, never a generated build header. */
enum mos_prefill_kernel {
 MOS_PREFILL_BROADCAST,
 MOS_PREFILL_NORM_RS,
 MOS_PREFILL_SILU,
 MOS_PREFILL_MIX_R,
 MOS_PREFILL_WRITE,
 MOS_PREFILL_WRITE_NORM_RS,
 MOS_PREFILL_GDN_GATES,
 MOS_PREFILL_GDN_CONV,
 MOS_PREFILL_GDN_CONV_TILED,
 MOS_PREFILL_GDN_CONV_HIST,
 MOS_PREFILL_GDN_L2,
 MOS_PREFILL_GDN_REC_KH3,
 MOS_PREFILL_GDN_CHUNK_PREP,
 MOS_PREFILL_GDN_CHUNK_SCAN,
 MOS_PREFILL_UPMIX,
 MOS_PREFILL_GDN_REC_KH,
 MOS_PREFILL_GDN_OUT_NORM,
 MOS_PREFILL_TO_F16,
 MOS_PREFILL_TO_BF16,
 MOS_PREFILL_ROUTE16,
 MOS_PREFILL_SWIGLU_PAIR,
 MOS_PREFILL_MOE_COMBINE,
 MOS_PREFILL_MOE_COMBINE_WRITE_NORM_RS,
 MOS_PREFILL_MOE_COMBINE4,
 MOS_PREFILL_DEQUANT_Q2_0,
 MOS_PREFILL_DEQUANT_IQ4_XS_F32,
 MOS_PREFILL_PLE_RMS,
 MOS_PREFILL_PLE_GATE,
 MOS_PREFILL_PLE_BROADCAST,
 MOS_PREFILL_PLE_CONV_RESIDUAL,
 MOS_PREFILL_PLE_HISTORY_ROWS,
 MOS_PREFILL_FWHT256,
 MOS_PREFILL_ROPE,
 MOS_PREFILL_RMS_ROWS,
 MOS_PREFILL_SPLIT_Q,
 MOS_PREFILL_GATE_ATTN,
 MOS_PREFILL_KV_APPEND,
 MOS_PREFILL_INDEXER_FIRST,
 MOS_PREFILL_INDEXER_BLOCKS,
 MOS_PREFILL_INDEXER_TAIL,
 MOS_PREFILL_SCORES_TC,
 MOS_PREFILL_SCORES_TAIL,
 MOS_PREFILL_TOPK_REG,
 MOS_PREFILL_PROMPT_ATTN,
 MOS_PREFILL_CUTLASS_BF16_128X64,
 MOS_PREFILL_CUTLASS_F16_128X64,
 MOS_PREFILL_CUTLASS_BF16_64X64,
 MOS_PREFILL_CUTLASS_F16_64X64,
 MOS_PREFILL_GROUP_GATHER,
 MOS_PREFILL_MMQ_SWIGLU,
 MOS_PREFILL_MMVF_32,
 MOS_PREFILL_MMVF_64,
 MOS_PREFILL_MMVF_96,
 MOS_PREFILL_MMVF_128,
 MOS_PREFILL_MMVF_160,
 MOS_PREFILL_MMVF_192,
 MOS_PREFILL_MMVF_224,
 MOS_PREFILL_MMVF_256,
 MOS_PREFILL_DEQUANT_Q4_K,
 MOS_PREFILL_DEQUANT_Q5_K,
 MOS_PREFILL_DEQUANT_Q8_0,
 MOS_PREFILL_DEQUANT_Q6_K,
 MOS_PREFILL_DEQUANT_IQ4_XS,
 MOS_PREFILL_DEQUANT_IQ4_NL,
 MOS_PREFILL_GROUP_COUNT,
 MOS_PREFILL_GROUP_PLACE,
 MOS_PREFILL_CHOICE_SCAN,
 MOS_PREFILL_CHOICE_MAP,
 MOS_PREFILL_CHOICE_PATCH,
 MOS_PREFILL_CHOICE_GATHER,
 MOS_PREFILL_CHOICE_DIAGONAL,
 MOS_PREFILL_CHOICE_COPY,
 MOS_PREFILL_CUTLASS_BF16_64X64_K32,
 MOS_PREFILL_CUTLASS_F16_64X64_K32,
 MOS_PREFILL_CUTLASS_SPLIT_REDUCE,
 MOS_PREFILL_ROLE_COUNT
};
struct mos_prefill_module {u64 offset,bytes;};
struct mos_prefill_entry {u32 module,reserved;const char *name;};
struct mos_prefill_mmq {u32 type,fallback,j,i,threads,stream_k,shared,layout,kernel,fixup;};
struct mos_flash_prompt_source {
 const u8 *raw;u64 bytes;const struct mos_prefill_module *module;
 const void *entry_wire;const struct mos_prefill_mmq *mmq;const u32 (*quantize)[2];
 u32 modules,kernels,mmq_rows,quantize_rows,nv_module,nv_asm,chunk,flags;
 struct mos_flash_weights weights;
};
int mos_model_flash_prompt_parse(const void *,u64,struct mos_flash_prompt_source *);
struct mos_flash_prompt_layout {
 u64 bytes,module_va,module_offset,entries,kernels,template_offset,tokens;
 u64 share_cpu_ns,share_gpu_ns,share_cpu_n,share_gpu_n,share_take;
};
struct mos_flash_prompt_bound {
 u64 *module_va,*module_offset;struct mos_prefill_entry *entries;
 void *kernels;u64 *template_offset;int *tokens;
 u64 *share_cpu_ns,*share_gpu_ns;u32 *share_cpu_n,*share_gpu_n;u16 *share_take;
};
int mos_model_flash_prompt_layout(const struct mos_flash_prompt_source *,u32,u32,struct mos_flash_prompt_layout *);
int mos_model_flash_prompt_bind(const struct mos_flash_prompt_source *,u32,u32,void *,u64,struct mos_flash_prompt_bound *);
#endif
