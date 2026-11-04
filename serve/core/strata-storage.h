/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_STRATA_STORAGE_H
#define MODELOS_STRATA_STORAGE_H
#include <linux/types.h>
struct mos_strata_disk;
/* Image owns the handle; Instance owns destination pages and completion. */
int mos_strata_disk_open(const char *disk, struct mos_strata_disk **result);
int mos_strata_disk_read(struct mos_strata_disk *disk, u64 sector,
			void *destination, size_t bytes);
void mos_strata_disk_close(struct mos_strata_disk *disk);
#endif
