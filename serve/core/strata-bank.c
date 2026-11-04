// SPDX-License-Identifier: MIT
/* Restore immutable host-bank references; the Image owns maps/reference
 * identity, the Instance owns bank/scratch pages. Publish no GPU aliases until
 * all reads and recorded hashes have succeeded. No captured CPU expert result
 * substitutes for production computation. */
#include <linux/errno.h>
#include <linux/string.h>
#include "strata-image.h"
#include "strata-recorded-hash.h"

int mos_strata_bank_restore(struct mos_strata_reader *reader,
		const struct mos_strata_file *files, u32 file_count,
		const struct mos_strata_bank_ref *refs, u32 count,
		void *bank, size_t capacity)
{
	u32 i, j;
	u64 end = 0;
	if (!reader || !files || !file_count || !refs || !count || !bank)
		return -EINVAL;
	for (i = 0; i < file_count; i++)
		if (mos_strata_file_validate(&files[i])) return -EINVAL;
	/* Validate the entire plan before touching Instance pages. A partial read
	 * failure still requires the caller to discard this unpublished bank. */
	for (i = 0; i < count; i++) {
		const struct mos_strata_bank_ref *r = &refs[i];
		if (!r->file || r->file > file_count || !r->bytes || r->bytes > 4096 ||
		    r->bank_offset < end || r->bank_offset > capacity ||
		    r->bytes > capacity-r->bank_offset ||
		    r->file_offset > files[r->file-1].bytes ||
		    r->bytes > files[r->file-1].bytes-r->file_offset)
			return -EINVAL;
		end = r->bank_offset+r->bytes;
	}
	for (i = 0; i < count; i = j) {
		const struct mos_strata_bank_ref *first = &refs[i];
		u64 bytes = first->bytes;
		int ret;
		j = i+1;
		/* Coalesce metadata pages, preserving the recorded per-page hashes. */
		while (j < count && refs[j].file == first->file &&
		       refs[j].file_offset == first->file_offset+bytes &&
		       refs[j].bank_offset == first->bank_offset+bytes) {
			bytes += refs[j].bytes;
			j++;
		}
		ret = mos_strata_file_read(reader, &files[first->file-1], first->file_offset,
				(char *)bank+first->bank_offset, bytes);
		if (ret) return ret;
		while (i < j) {
			const struct mos_strata_bank_ref *r = &refs[i++];
			if (mos_strata_recorded_hash((unsigned char *)bank+r->bank_offset,r->bytes) != r->hash)
				return -EILSEQ;
		}
	}
	return 0;
}
