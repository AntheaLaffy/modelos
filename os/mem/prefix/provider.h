/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_SNAPSHOT_PROVIDER_H
#define MODELOS_SNAPSHOT_PROVIDER_H
#include "snapshot.h"
#include "../mapped.h"
#include "../../image/checkpoint.h"
/* One opaque descriptor in the original prefix owner allocation. These ports
 * borrow model fields and original Native Frame/StateCopy; no model loop. */
struct mos_snapshot_provider_ports {
 struct mos_mapped_ram_ports ram;struct mos_mapped_ram_move_ports movement;
 int (*describe)(void *,struct mos_committed_version *,struct mos_checkpoint_schema_workspace *);
 int (*schema)(void *,const unsigned char **,mos_mem_u64 *);
 int (*read_version)(void *,struct mos_committed_version *);
 int (*prepare)(void *,void *,const struct mos_checkpoint_frame_layout *,void *,mos_mem_u64,mos_mem_u64,const struct mos_committed_version *,mos_mem_u32);
 int (*poll)(void *);int (*result)(void *,struct mos_committed_version *);
 int (*guard)(void *,void *,mos_mem_u32 moving);void (*observe)(void *,mos_mem_u32,mos_mem_u64);
 mos_mem_u64 checkpoint_bytes;
};
mos_mem_u64 mos_snapshot_provider_bytes(mos_mem_u64 checkpoint_bytes);
int mos_snapshot_provider_post(void *,void *,const struct mos_snapshot_provider_ports *);
int mos_snapshot_provider_poll(void *,void *);
int mos_snapshot_provider_restore(void *,void *);
int mos_snapshot_provider_retire(void *,void *);
int mos_snapshot_provider_suspend(void *,void *,mos_mem_u32 tier);
int mos_snapshot_provider_resume(void *,void *);
int mos_snapshot_provider_info(void *,struct mos_prefix_snapshot_info *);
#endif
