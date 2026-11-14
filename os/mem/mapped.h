/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_MAPPED_RAM_H
#define MODELOS_MAPPED_RAM_H
#include "mem.h"
struct mos_mapped_ram_ports {
 int (*allocate)(mos_mem_u32,mos_mem_u64,mos_mem_u64,struct mos_object_id *);
 void *(*address)(struct mos_object_id,mos_mem_u64);
 int (*location)(struct mos_object_id,mos_mem_u64 *,mos_mem_u64 *,mos_mem_u32 *);
 int (*free)(struct mos_object_id);
 int (*acquire)(mos_mem_u64,mos_mem_u64,mos_mem_u64 *,mos_mem_u64 *);
 int (*release)(mos_mem_u64);
 int (*map)(struct mos_object_id,mos_mem_u64,mos_mem_u64 *);
 int (*unmap)(mos_mem_u64);
 int (*poll)(mos_mem_u64);
};
struct mos_mapped_ram_move_ports {
 int (*post)(struct mos_object_id,mos_mem_u32,mos_mem_u64 *);
 int (*poll)(mos_mem_u64,int *result);
};
struct mos_mapped_ram {
 struct mos_mapped_ram_ports ports;struct mos_object_id object;void *cpu;
 mos_mem_u64 bytes,va,lease,ticket;mos_mem_u32 phase;int error;
};
/* Stable zeroed job. ObjectMemory charges all actual backing. Post copies
 * ports and starts an asynchronous mapping. poll==1 admits GPU use; errors
 * retain accepted ownership. Never free a failed/unknown mapping by hand. */
int mos_mapped_ram_post(struct mos_mapped_ram *,const struct mos_mapped_ram_ports *,mos_mem_u64 bytes);
int mos_mapped_ram_poll(struct mos_mapped_ram *);
/* Drop only the mapping after all data users fence; preserve Object/bytes.
 * resume acquires a fresh VA and mapping; 1 follows its actual MMU fence. */
int mos_mapped_ram_suspend(struct mos_mapped_ram *);
int mos_mapped_ram_resume(struct mos_mapped_ram *);
/* After suspend==1 only: same generation-bearing Object moves through the
 * ordinary Memory/Step owner. Both locations stay owned until terminal.
 * Identical immutable ports through poll; pending CPU/VA pointers are null.
 * poll re-resolves RAM only AFTER Memory commit, including a different PA.
 * Unfenced error retains ownership; negative fenced outcome preserves source. */
int mos_mapped_ram_move_post(struct mos_mapped_ram *,const struct mos_mapped_ram_move_ports *,mos_mem_u32 tier);
int mos_mapped_ram_move_poll(struct mos_mapped_ram *,const struct mos_mapped_ram_move_ports *);
/* Join all data/compute users first. 0 pending,1 retired,negative retained.
 * Physical backing and VA remain owned until the actual unmap fence. */
int mos_mapped_ram_retire(struct mos_mapped_ram *);
#endif
