/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_OFFLOAD_MOVES_H
#define MODELOS_OFFLOAD_MOVES_H
#include "../core/strata-cpu.h"
struct mos_strata_disk;
/* Exclusive serialized Image/Instance owner; no legacy disk reader during a
 * Move. reserve holds both tiers in M4's table; load fences before commit.
 * destination=0 chooses RAM placement; source/destination/bytes are byte units.
 * Slots0..7 bound descriptor storage, not placement policy or model size. */
int mos_offload_image_bind(struct mos_strata_disk *);
int mos_offload_image_reserve(mos_u32,mos_u64 source,mos_u64 destination,mos_u64 bytes);
int mos_offload_image_load(mos_u32);
int mos_offload_image_location(mos_u32,mos_u64 *address,mos_u64 *bytes);
int mos_offload_image_release(mos_u32);
int mos_offload_image_unbind(void);
#endif
