// SPDX-License-Identifier: MIT
/* File-offset adapter over the existing virtio/DMA read path. No filesystem,
 * new compute kernel, global bounce buffer, or residency policy. */
#include <linux/errno.h>
#include <linux/kernel.h>
#include <linux/sched.h>
#include <linux/string.h>
#include "strata-image.h"
#include "strata-storage.h"

int mos_strata_file_validate(const struct mos_strata_file *file)
{
	u64 end = 0;
	u32 i;
	if (!file || !file->bytes || !file->extents || !file->count || file->count > (1U<<20))
		return -EINVAL;
	for (i = 0; i < file->count; i++) {
		const struct mos_strata_extent *e = &file->extents[i];
		if (!e->bytes || e->offset != end || e->bytes > file->bytes-end ||
		    !IS_ALIGNED(e->offset, 512) ||
		    (i+1 < file->count && !IS_ALIGNED(e->bytes, 512)) ||
		    (e->sector != ~0ULL && e->sector > (~0ULL>>9)-(e->bytes>>9)-1))
			return -EINVAL;
		end += e->bytes;
	}
	return end == file->bytes ? 0 : -EINVAL;
}

int mos_strata_file_read(struct mos_strata_reader *reader,
		const struct mos_strata_file *file, u64 offset, void *output, size_t bytes)
{
	u32 index = 0;
	size_t done = 0;
	if (!reader || !reader->disk || !reader->scratch || !output || current->mm ||
	    !file || offset > file->bytes || bytes > file->bytes-offset ||
	    reader->capacity < 512 || reader->capacity > (64U<<20) ||
	    !IS_ALIGNED(reader->capacity, 512) || !IS_ALIGNED((unsigned long)reader->scratch, 512))
		return -EINVAL;
	/* Image admission validates the whole map once. Locate only the requested
	 * range here. Extents and reader storage must outlive accepted I/O. */
	while (index < file->count && offset >= file->extents[index].offset+file->extents[index].bytes)
		index++;
	while (done < bytes) {
		const struct mos_strata_extent *e;
		u64 within;
		size_t head, count, transfer;
		int ret;
		if (index >= file->count) return -EINVAL;
		e = &file->extents[index];
		if (offset < e->offset) return -EINVAL;
		within = offset-e->offset;
		count = min_t(u64, bytes-done, e->bytes-within);
		if (!count) return -EINVAL;
		if (e->sector == ~0ULL) {
			memset((char *)output+done, 0, count);
		} else {
			head = within & 511;
			count = min_t(size_t, count, reader->capacity-head);
			transfer = ALIGN(head+count, 512);
			ret = mos_strata_disk_read(reader->disk, e->sector+(within>>9), reader->scratch, transfer);
			if (ret) return ret;
			memcpy((char *)output+done, (char *)reader->scratch+head, count);
		}
		done += count;
		offset += count;
		if (within+count == e->bytes) index++;
	}
	return 0;
}
