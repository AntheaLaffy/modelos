/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_DISK_CACHE_H
#define MODELOS_DISK_CACHE_H
#include "../../mem/mem.h"
/* Serialized role owner. Explicit writable, FLUSH-capable cache-vdX; device
 * remains held for all cache Objects. No source/boot inference or promotion. */
int mos_role_cache_open(const char *name);
mos_mem_u64 mos_role_cache_bytes(void);
/* Join all compute/MMU/data leases first. The original Object generation
 * survives. Both allocations stay held until the existing Move Step drains. */
int mos_role_cache_move_post(struct mos_object_id,mos_mem_u32 tier,mos_mem_u64 *ticket);
/* 0 pending,1 terminal fence with *result (0/-error). Negative has NO fence. */
int mos_role_cache_move_poll(mos_mem_u64 ticket,int *result);
int mos_role_cache_move_cancel(mos_mem_u64 ticket);
#endif
