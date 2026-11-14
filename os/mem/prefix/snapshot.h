/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_PREFIX_SNAPSHOT_H
#define MODELOS_PREFIX_SNAPSHOT_H
#include "prefix-cache.h"
struct mos_prefix_snapshot_info {mos_mem_u64 consumed,payload_bytes,backing_bytes;};
struct mos_prefix_snapshot_ports {
 int (*allocate)(mos_mem_u32,mos_mem_u64,mos_mem_u64,struct mos_object_id *);
 void *(*address)(struct mos_object_id,mos_mem_u64);
 int (*free)(struct mos_object_id);
 int (*post)(void *,void *);int (*poll)(void *,void *);
 int (*restore)(void *,void *);int (*retire)(void *,void *);
 int (*info)(void *,struct mos_prefix_snapshot_info *);
 int (*suspend)(void *,void *,mos_mem_u32 target_tier);int (*resume)(void *,void *);
 mos_mem_u64 descriptor_bytes,disk_bytes;
};
struct mos_prefix_restore_receipt {mos_mem_u64 ticket;mos_mem_u32 consumed,tier;};
int mos_prefix_snapshot_budget(mos_mem_u64 descriptor,mos_mem_u64 tokens,mos_mem_u64 backing,mos_mem_u64 *);
int mos_prefix_snapshot_create(void *model,const struct mos_prefix_snapshot_ports *,
 const struct mos_prefix_identity *,mos_mem_u64 ram_budget,void **owner);
int mos_prefix_snapshot_save(void *owner,const mos_mem_u32 *key,mos_mem_u64 length,mos_mem_u64 scope);
/* 0pending,1published,2skipped,negative retains ownership. */
int mos_prefix_snapshot_save_poll(void *owner);
/* 0pending (exact ticket),1restored,2miss; error never becomes a miss. */
int mos_prefix_snapshot_restore(void *owner,const mos_mem_u32 *key,mos_mem_u64 length,
 mos_mem_u64 scope,struct mos_prefix_restore_receipt *);
int mos_prefix_snapshot_restore_poll(void *owner,mos_mem_u64 ticket,struct mos_prefix_restore_receipt *);
int mos_prefix_snapshot_retire(void *owner);
mos_mem_u64 mos_prefix_snapshot_publications(void *owner);
int mos_prefix_snapshot_park(void *owner);
int mos_prefix_snapshot_rebind(void *owner,void *model,const struct mos_prefix_identity *);
#endif
