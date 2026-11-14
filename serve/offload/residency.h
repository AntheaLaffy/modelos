/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_OFFLOAD_RESIDENCY_H
#define MODELOS_OFFLOAD_RESIDENCY_H
#include "../core/strata-cpu.h"
#include "../../os/mem/placement/placement.h"
#define MOS_STRATA_RAM MOS_MEMORY_RAM
#define MOS_STRATA_GPU MOS_MEMORY_GPU
/* Retained producer ABI spelling; the table is the shared group mechanism. */
#define mos_strata_residency mos_residency
/* Immutable Image identity and initial tier map, compiled from production state. */
struct mos_strata_tier_image {
	mos_u32 layers,experts;
	const struct mos_strata_expert_format *formats;
	const mos_u32 *pcie_num;
	const struct mos_strata_residency *initial;
};
/* Each Instance owns its mutable residency and all associated backing/fences.
 * The owner drains workers/GPU before unbinding or releasing RM allocations. */
struct mos_strata_tier_instance {
	struct mos_group_image group_image;
	struct mos_group group;
	const struct mos_strata_tier_image *image;
	struct mos_strata_residency *residency;
	void *backing;
 /* Resolve a member against its current physical allocation, never treating
  * an allocation ID as the logical member key. */
	int (*ram)(void *,mos_u64,mos_u32,mos_u64,mos_u64,const void **);
};
struct mos_strata_expert_view {
	const struct mos_strata_expert_format *format;
	const void *ram;
	mos_u64 gpu_va,ram_gpu_va;
	mos_u32 flags,pcie_num;
	int slot;
};
#ifdef __cplusplus
extern "C" {
#endif
int mos_strata_tier_bind(struct mos_strata_tier_instance *,
	const struct mos_strata_tier_image *,struct mos_strata_residency *,mos_u64,
	void *,int (*)(void *,mos_u64,mos_u32,mos_u64,mos_u64,const void **));
int mos_strata_tier_expert(const struct mos_strata_tier_instance *,mos_u32,
	mos_u32,struct mos_strata_expert_view *);
/* Snapshot this Instance's current placement into its mapped GPU routing
 * table. RAM/disk experts use-1; GPU experts use their actual resident slot.
 * Run as a CPU Op with the owner retaining both views and all GPU readers
 * fenced. No allocation, RAM callback, DMA or publication occurs here.
 * capacity is BYTES. Invalid input leaves the complete output unchanged. */
int mos_strata_tier_slots(const struct mos_strata_tier_instance *,int *,mos_u64);
/* The immutable admitted48-layer Image descriptor, not a running model. */
const struct mos_strata_tier_image *mos_strata_initial_tier_image(void);
void mos_strata_tier_unbind(struct mos_strata_tier_instance *);
#ifdef __cplusplus
}
#endif
#endif
