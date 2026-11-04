/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_STRATA_IMAGE_H
#define MODELOS_STRATA_IMAGE_H
#include <linux/types.h>
struct mos_strata_disk;
/* Immutable Image metadata. A hole has sector=~0ULL. The runtime has no
 * ext4/path lookup or page cache. Each Instance owns its reader scratch. */
struct mos_strata_extent {
	u64 offset, sector, bytes;
};
struct mos_strata_file {
	u64 bytes;
	const struct mos_strata_extent *extents;
	u32 count;
};
struct mos_strata_reader {
	struct mos_strata_disk *disk;
	void *scratch;
	size_t capacity;
};
struct mos_strata_bank_ref {
	u32 file, bytes;
	u64 file_offset, bank_offset, hash;
};
int mos_strata_file_validate(const struct mos_strata_file *file);
int mos_strata_file_read(struct mos_strata_reader *reader,
		const struct mos_strata_file *file, u64 offset, void *output, size_t bytes);
int mos_strata_bank_restore(struct mos_strata_reader *reader,
		const struct mos_strata_file *files, u32 file_count,
		const struct mos_strata_bank_ref *references, u32 count,
		void *bank, size_t capacity);
#endif
