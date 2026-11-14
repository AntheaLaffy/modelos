/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_PREFILL_RESIDENT_H
#define MODELOS_PREFILL_RESIDENT_H
#include "../core/core.h"
#include "../../os/mem/placement/placement.h"
/* Inspect the CURRENT group without partitioning order or changing routing.
 * Only a real GPU home avoids a copy; inconsistent flags retain the streamed
 * boundary and the walk's existing error handling. */
static inline bool mos_prefill_group_needs_copy(const struct mos_residency *table,
 const u32 *order,u32 first,u32 count)
{
 for(u32 i=0;i<count;i++) {
  const struct mos_residency *r=table+order[first+i];
  if(!((r->flags&MOS_MEMORY_GPU)&&r->gpu_va&&r->slot>=0))return true;
 }
 return false;
}
/* Disk-only keys need bounded typed restoration; no tier publication is
 * inferred just because a staging copy temporarily supplies the group. */
static inline bool mos_prefill_group_needs_disk(const struct mos_residency *table,
 const u32 *order,u32 first,u32 count)
{
 for(u32 i=0;i<count;i++)
  if(!(table[order[first+i]].flags&(MOS_MEMORY_GPU|MOS_MEMORY_RAM)))return true;
 return false;
}
#endif
