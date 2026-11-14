/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_FLASH_DECISION_H
#define MODELOS_FLASH_DECISION_H
/* Host composer of existing device operators; no device code is generated. */
struct mos_flash_choice_layout {
 u64 host_bytes,device_bytes,take,cpu_patch,gpu_patch,flags,device_flags;
};
struct mos_flash_choice_input {
 u32 experts,entries,cpu_patches,gpu_patches;
 u64 host,device,counts;
 u32 roles[7]; /* count, scan, map, patch, gather<uint4>, strided, i32 copy */
};
struct mos_flash_choice_op {
 u32 role,grid,block,shared,used,reserved;u8 args[48];
};
int mos_flash_choice_layout(u32,u32,struct mos_flash_choice_layout *);
int mos_flash_choice_seed(u32,u32,u32,void *,u64);
int mos_flash_choice_compose(const struct mos_flash_choice_input *,void *,
 int (*)(void *,const struct mos_flash_choice_op *));
#endif