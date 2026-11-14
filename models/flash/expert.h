/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_FLASH_EXPERT_H
#define MODELOS_FLASH_EXPERT_H
struct mos_flash_expert_abi {u32 residency,entry,layer,object,backing,move_item,placement_pair,copy,policy_pair,observation,policy_row,format;};
struct mos_flash_expert_workspace {u64 bytes;u32 count,layer_count;u64 residency,selected,entries,layers,expert_ram,expert_backing,expert_spare,expert_keys,expert_targets,expert_layers,expert_profile,expert_offsets,gpu_layer_slots,placement_items,placement_pairs,placement_copies,priorities,strata_candidates,strata_candidate_indices,strata_victims,strata_order,strata_pairs,strata_chosen,observations,policy_rows,formats;};
int mos_model_flash_expert_layout(const void *,u64,u64,const struct mos_flash_expert_abi *,struct mos_flash_expert_workspace *);
struct mos_flash_expert_source {struct mos_strata_tier_image image;const unsigned char (*keys)[3][16];const unsigned char *ple;};
int mos_model_flash_expert_source(const void *,u64,struct mos_flash_expert_source *);
int mos_model_flash_expert_cpu_bind(struct mos_flash_expert_source *,struct mos_strata_expert_format *,u64,u64 (*)(u32,u32));
#endif
