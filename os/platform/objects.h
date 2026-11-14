/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_PLATFORM_OBJECTS_H
#define MODELOS_PLATFORM_OBJECTS_H
#include <linux/types.h>
/* All calls run on the single owner core, after bring-up. This is the shared
 * core memory.rs table; IDs include namespace and generation, not pointers. */
#include "../mem/mem.h"
/* Only explicitly reserved physical VRAM belongs here. BAR size/free-looking
 * addresses are not proof of ownership. Existing Qwen mappings stay pinned. */
int mos_role_memory_add_vram(u64 physical, u64 bytes);
/* tier 0=RAM,1=VRAM; managed VA must be an Image-reserved interval. */
int mos_role_gpu_init(u64 root, u32 tier, u64 va, u64 bytes);
/* Device-owned address leases use the admitted private Image domain when
 * that root is bound, otherwise the producer arena. Physical object capacity
 * is independent. A lease
 * is released only after all maps, aliases and MMU fences have retired. */
int mos_role_gpu_va_acquire(u64 bytes, u64 alignment, u64 *ticket, u64 *address);
int mos_role_gpu_va_acquire_at(u64 va, u64 bytes, u64 *ticket);
int mos_role_gpu_image_domain(u64 root, u32 tier, u64 va, u64 bytes,
                             u64 protected_va, u64 protected_bytes,
                             u64 owner_va, u64 owner_bytes);
int mos_role_gpu_va_release(u64 ticket);
/* kind 0=tensor,1=KV,2=expert,3=gradient,4=program; object-sized allocation. */
int mos_role_vram_alloc(u32 kind, u64 bytes, u64 alignment, struct mos_object_id *id);
int mos_role_ram_alloc(u32 kind, u64 bytes, u64 alignment, struct mos_object_id *id);
int mos_role_object_free(struct mos_object_id id);
int mos_role_object_location(struct mos_object_id id, u64 *physical, u64 *bytes, u32 *tier);
int mos_role_memory_contains(u64 physical, u64 bytes);
/* Shared RAM backing maps SYS_COH with VER3 PCF uncached GPU access: CPU
 * writes to reused host backing must not read stale GPU L2 lines. VRAM maps
 * cached VID. Fence every Op using the
 * affected VA before map/unmap. No reuse until poll
 * returns 1. Map/unmap post return 0; poll 0=pending,1=complete,<0=errno.
 * Errors retain ownership; there is no unsafe rollback after partial writes. */
int mos_role_gpu_map(struct mos_object_id id, u64 va, u64 *ticket);
int mos_role_gpu_unmap(u64 ticket);
int mos_role_gpu_poll(u64 ticket);
/* One bounded address wait for the exact release value, including zero.
 * cycles is a TSC-tick budget; every wake returns to the owner for progress.
 * 1=exact match,0=spurious/budget wake,-22=invalid address. UMONITOR/recheck/
 * UMWAIT on WAITPKG CPUs, one pause otherwise. Channel poll retires the Op. */
int mos_role_wait_word(volatile const u32 *word,u32 expected,u32 cycles);
/* Fenced live mapping:4096 or2097152; pending/stale returns negative errno. */
int mos_role_gpu_mapping_granule(u64 ticket);
#include "../dev/gpu/mapping.h"
/* Relocate a uniquely mapped object at a work fence. The fresh ticket replaces
 * the old mapping ticket. Poll its temporary alias's MMU fence before reading
 * copy operands; copy ALL bytes with an actual data fence, then commit. Poll
 * again before using the stable VA or releasing either backing. Partial errors
 * retain both ranges; this API cannot manufacture a DMA completion. */
int mos_role_gpu_move_post(u64 mapping, u32 tier, u64 copy_va, u64 *ticket);
int mos_role_gpu_move_copy(u64 ticket, u64 *source, u64 *destination, u64 *bytes);
int mos_role_gpu_move_commit(u64 ticket);
u64 mos_role_object_stats(u64 bytes[15]);
/* Free backing in the actual admitted physical pools, not a BAR/VA span. */
int mos_role_sort_u32(u32 *items,u32 count,int (*compare)(u32,u32,const void *),const void *context);
u64 mos_role_memory_free_bytes(void);
u64 mos_role_memory_free_vram_bytes(void);
/* Full allocation granules summed across disjoint physical RAM extents. */
u64 mos_role_memory_aligned_ram_bytes(u64 alignment);
u64 mos_role_memory_largest_ram_bytes(u64 alignment);
u64 mos_role_memory_largest_vram_bytes(u64 alignment);

/* Physical backing boundaries follow the actual GPU page-table geometry. */
struct mos_gpu_backing_geometry {u64 granule,span;};
int mos_role_gpu_backing_geometry(struct mos_gpu_backing_geometry *);
#endif
