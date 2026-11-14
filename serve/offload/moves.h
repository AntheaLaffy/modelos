/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_OFFLOAD_MOVES_H
#define MODELOS_OFFLOAD_MOVES_H
#include "../core/strata-cpu.h"
struct mos_strata_disk;
/* Exclusive serialized Image/Instance owner; no legacy disk reader during a
 * Move. reserve holds both tiers in M4's table; load fences before commit.
 * destination=0 chooses RAM placement; source/destination/bytes are byte units.
 * Slots0..7 retain boot source descriptors; slot8 is the serialized scratch
 * Move used by PLE/Expert/Tensor inputs, outside those descriptor lifetimes. */
enum { MOS_OFFLOAD_IMAGE_BOOT_SLOTS=8,
       MOS_OFFLOAD_IMAGE_SCRATCH_SLOT=MOS_OFFLOAD_IMAGE_BOOT_SLOTS,
       MOS_OFFLOAD_IMAGE_SLOTS=MOS_OFFLOAD_IMAGE_SCRATCH_SLOT+1 };
int mos_offload_image_bind(struct mos_strata_disk *);
struct mos_disk_extent { mos_u64 logical,physical,bytes; };
/* Disk-tier addresses name their source: byte b of source n is
 * MOS_OFFLOAD_SOURCE(n)+b. Every reservation and row batch carries it, so a
 * model holding the timing pack and another model's bootstrap Image reads
 * share the Move queue. */
enum { MOS_OFFLOAD_SOURCE_BOOT=0, MOS_OFFLOAD_SOURCE_PACK=1,
       MOS_OFFLOAD_SOURCE_MODEL=3, MOS_OFFLOAD_MODEL_DEVICES=8 };
/* source2 belongs exclusively to the writable cache device. */
#define MOS_OFFLOAD_SOURCE(n) ((mos_u64)(n)<<48)
/* Copy a validated immutable view into owner metadata. source0 is bootstrap,
 * source1 the timing pack, source3..10 the eight model device ordinals;
 * source2 is reserved for writable cache. Admitted geometry cannot change.
 * Logical intervals are contiguous from0; physical bytes stay on this selected
 * device. Each source has its own binding; a Move posts only while the source
 * it was reserved in is bound. */
int mos_offload_image_bind_view(struct mos_strata_disk *,mos_u32 source,
    const struct mos_disk_extent *,mos_u32 count);
/* source is a Disk-tier address in a bound source. */
int mos_offload_image_reserve(mos_u32,mos_u64 source,mos_u64 destination,mos_u64 bytes);
/* Same reservation/Move; kind0=tensor,1=KV,2=expert,3=gradient,4=program. */
int mos_offload_image_reserve_typed(mos_u32,mos_u64 source,mos_u64 destination,mos_u64 bytes,mos_u32 kind);
/* Initialize an already allocated RAM Object range. Caller excludes readers
 * until image_poll fences; the port pins both Objects and frees no target.
 * Post with image_post; completion needs no scratch release. */
int mos_offload_image_reserve_into(mos_u32,mos_u64 source,mos_u64 destination,mos_u64 bytes);
int mos_offload_image_load(mos_u32);
/* The same serialized owner can overlap device bring-up with this Move.
 * post returns0 on admission; poll returns0 pending,1 committed,<0 failure.
 * No other reader, reservation or unbind while the Step is active. */
int mos_offload_image_post(mos_u32);
/* Nonblocking Move->CPU: keep callback/context until poll fences the graph. */
int mos_offload_image_post_cpu(mos_u32,int (*)(void *,mos_u32),void *);
/* Cold row batch, all in flight together, from one bound source (offsets are
 * Disk-tier addresses). Row n lands at destination+n*stride and starts
 * shifts[n] bytes in. Destination stays pinned until poll is nonzero.
 * Post is -16 while a Move holds the queue; poll is 0 pending,1 fenced,-5 failed. */
int mos_offload_rows_post(const mos_u64 *offsets,mos_u32 count,mos_u32 bytes,mos_u64 destination,mos_u64 stride,mos_u32 *shifts);
int mos_offload_rows_poll(void);
int mos_offload_image_poll(void);
/* Boot owner retains callback/context and exclusively owns CPU1. The CPU Op
 * depends on the disk Move; placement commits only after both fence. */
int mos_offload_image_load_cpu(mos_u32,int (*)(void *,mos_u32),void *,mos_u64 *copy_fence_ns);
/* Reserved destination for dependent Ops only, before placement publication. */
int mos_offload_image_target(mos_u32,mos_u64 *address,mos_u64 *bytes);
int mos_offload_image_location(mos_u32,mos_u64 *address,mos_u64 *bytes);
struct mos_object_id;
/* One model owner per Image slot. acquire pins the resident object after the
 * Move fences; put requires every CPU/ELF/GPU user fenced. Disk unbind does
 * not end this lifetime. Failed acquisition leaves the output unchanged. */
int mos_offload_image_acquire(mos_u32,struct mos_object_id *);
int mos_offload_image_put(mos_u32);
int mos_offload_image_release(mos_u32);
/* unbind releases source0; unbind_view any source. -16 while a Move or row
 * batch reads that source. */
int mos_offload_image_unbind(void);
int mos_offload_image_unbind_view(mos_u32 source);
#endif
