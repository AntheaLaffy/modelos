/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_STRATA_STORAGE_H
#define MODELOS_STRATA_STORAGE_H
#include <linux/types.h>
struct mos_strata_disk;
struct mos_strata_io_stats {
	u64 read_bytes, read_requests;
	u32 inflight, peak_inflight;
};
#ifdef CONFIG_MODELOS_ROLE_BOOT
struct mos_strata_disk_completion {u64 cookie;int result;};
u64 mos_strata_disk_bytes(struct mos_strata_disk *);
u32 mos_strata_disk_read_limit(struct mos_strata_disk *);
u32 mos_strata_object_read_limit(struct mos_strata_disk *,u64 source,u64 destination,u32 bytes);
/* No waits, allocation or IRQs. NVMe accepts up to SQ depth minus one reads;
 * virtio uses one three-descriptor chain per read. Each owns its PRPs or
 * chain/staging until its cookie completes. post: 0 accepted, -16 busy, negative error.
 * poll: 0 pending, 1 fenced (result may fail), negative means no known fence.
 * Each post is within the negotiated device segment limit, sector aligned,
 * into contiguous admitted RAM. Aligned object reads use that same negotiated
 * limit. Byte-read geometry comes from object_read_limit: per-request MDTS
 * staging on NVMe, negotiated descriptor/per-request staging capacity on virtio.
 * One owner, no mixing blocking read/close while a DMA is in flight. */
/* Byte-addressed disk -> RAM model-object transport, including bounded bounce
 * staging for unaligned rows. A completion fences the entire object slice. */
int mos_strata_object_read_post(struct mos_strata_disk *,u64 cookie,u64 source,u64 destination,u32 bytes);
int mos_strata_object_read_poll(struct mos_strata_disk *,struct mos_strata_disk_completion *);
/* Only an explicitly opened cache-vdX device grants write authority. Its
 * complete capacity is exclusive cache storage, advertised writable and
 * FLUSH-capable. Model/boot handles cannot be promoted. Exact sector-aligned
 * cache objects need no read/modify/write or writes outside their range.
 * Data and queued flush commands retire through the SAME object_read_poll.
 * Flush waits for outstanding data commands to fence before admission. */
int mos_strata_object_write_validate(struct mos_strata_disk *,u64 destination,u64 bytes);
u32 mos_strata_object_write_limit(struct mos_strata_disk *,u64 source,u64 destination,u32 bytes);
int mos_strata_object_write_post(struct mos_strata_disk *,u64 cookie,u64 source,u64 destination,u32 bytes);
int mos_strata_object_flush_post(struct mos_strata_disk *,u64 cookie);

int mos_strata_disk_post(struct mos_strata_disk *,u64 cookie,u64 sector,void *,size_t);
int mos_strata_disk_poll(struct mos_strata_disk *,struct mos_strata_disk_completion *);
#endif
/* Image owns the handle; Instance owns destination object ranges and completion. */
/* Each selected virtio device has its own charged ring/staging and one
 * exclusive polled owner; model-vdX and cache-vdY can coexist. Reopening the
 * SAME device fails busy. "boot" is the independent NVMe metadata adapter;
 * neither boot nor immutable model handles acquire write authority. */
int mos_strata_disk_open(const char *disk, struct mos_strata_disk **result);
int mos_strata_disk_read(struct mos_strata_disk *disk, u64 sector,
			void *destination, size_t bytes);
void mos_strata_disk_close(struct mos_strata_disk *disk);
void mos_strata_disk_stats(struct mos_strata_disk *disk, struct mos_strata_io_stats *stats);
#endif
