/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_MEMORY_PLACEMENT_H
#define MODELOS_MEMORY_PLACEMENT_H
#include "../mem.h"
/* Bits describe available backings, not a preferred execution policy. */
enum { MOS_MEMORY_RAM=1, MOS_MEMORY_GPU=2, MOS_MEMORY_DISK=4 };
enum mos_select_variant { MOS_SELECT_WAIT, MOS_SELECT_GPU, MOS_SELECT_PCIE, MOS_SELECT_CPU };
#define MOS_VARIANT(v) (1U<<(v))
struct mos_group_extent { mos_mem_u64 member,offset,source,bytes; };
/* Image-owned geometry. A zero stride uses the member's typed byte extent. */
struct mos_group_image {
 const char *name;
 mos_mem_u64 rows,members,stride;
 const struct mos_group_extent *extents;
 mos_mem_u32 extent_count,variants;
};
/* Caller-owned, GPU-mappable table. No process pointers are followed by GPU
 * code; gpu_va/ram_gpu_va and slot are the published device operands. */
struct mos_residency {
 mos_mem_u32 flags,ram_allocation,gpu_allocation;
 int slot;
 mos_mem_u64 ram_offset,gpu_offset,gpu_va,ram_gpu_va,last_used;
 mos_mem_u64 bytes,cpu,epoch;
 mos_mem_u32 readers,moving,preferred,observed;
};
struct mos_group { const struct mos_group_image *image;struct mos_residency *table;mos_mem_u64 count,table_va; };
/* Filled from a device grant and boot measurements; zero cost means unknown,
 * not a guessed speed. The policy owns the interpretation of measured costs. */
struct mos_memory_tier { mos_mem_u64 capacity,used,bytes_per_second,latency_ns;mos_mem_u32 kind; };
struct mos_selection { mos_mem_u64 key,cpu,gpu,bytes,epoch;int slot;enum mos_select_variant variant; };
struct mos_move_item {struct mos_group *group;mos_mem_u64 key;struct mos_residency target;};
struct mos_move_op {struct mos_move_item *items;mos_mem_u64 count;int active,result;};
#ifdef __cplusplus
extern "C" {
#endif
int mos_group_bind(struct mos_group *,const struct mos_group_image *,struct mos_residency *,mos_mem_u64 capacity,mos_mem_u64 table_va);
int mos_group_select(const struct mos_group *,mos_mem_u64 key,mos_mem_u32 variants,struct mos_selection *);
int mos_group_acquire(struct mos_group *,mos_mem_u64 key,struct mos_selection *);
/* Pin placement/source metadata without Select or usage observation; supports disk-only records.
 * Output is disjoint; no readable backing is implied. Release at the user fence. */
int mos_group_pin(struct mos_group *,mos_mem_u64 key,mos_mem_u64 *epoch);
int mos_group_release(struct mos_group *,mos_mem_u64 key,mos_mem_u64 epoch);
int mos_group_slots(const struct mos_group *,int *,mos_mem_u64 bytes);
/* Both backings and immutable items survive the complete data/MMU fence. */
int mos_move_begin(struct mos_move_op *,struct mos_move_item *,mos_mem_u64 count);
int mos_move_finish(struct mos_move_op *,int fenced_result);
/* Physical capacity rounds UP to hold the final complete member. Only the
 * actual packer's consumed bytes are subtracted from logical remaining. */
mos_mem_u64 mos_mem_bank_bytes(mos_mem_u64 remaining,mos_mem_u64 largest,mos_mem_u64 granule);
#ifdef __cplusplus
}
#endif
#endif
