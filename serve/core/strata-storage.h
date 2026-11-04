/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_STRATA_STORAGE_H
#define MODELOS_STRATA_STORAGE_H
#include <linux/types.h>
struct mos_strata_disk;
struct mos_strata_io_stats {
	u64 read_bytes, read_requests;
	u32 inflight, peak_inflight;
};
/* Image owns the handle; Instance owns destination pages and completion. */
int mos_strata_disk_open(const char *disk, struct mos_strata_disk **result);
int mos_strata_disk_read(struct mos_strata_disk *disk, u64 sector,
			void *destination, size_t bytes);
void mos_strata_disk_close(struct mos_strata_disk *disk);
void mos_strata_disk_stats(struct mos_strata_disk *disk, struct mos_strata_io_stats *stats);
#endif
