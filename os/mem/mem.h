/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_MEMORY_H
#define MODELOS_MEMORY_H
#ifdef __KERNEL__
#include <linux/types.h>
typedef u64 mos_mem_u64;
typedef u32 mos_mem_u32;
#else
#include <stdint.h>
typedef uint64_t mos_mem_u64;
typedef uint32_t mos_mem_u32;
#endif
enum mos_location_tier {MOS_TIER_RAM=0,MOS_TIER_VRAM=1,MOS_TIER_DISK=2,MOS_TIER_COUNT=3};
struct mos_object_id {
#ifdef __cplusplus
 mos_mem_u64 namespace_id;
#else
 mos_mem_u64 namespace;
#endif
 mos_mem_u32 slot,generation;
};
#endif
