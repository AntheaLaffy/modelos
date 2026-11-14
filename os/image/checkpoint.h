/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_FLASH_CHECKPOINT_IMAGE_H
#define MODELOS_FLASH_CHECKPOINT_IMAGE_H
#include "../../serve/offload/data-image.h"
#include "../dev/gpu/checkpoint.h"
struct mos_checkpoint_image_copy {struct mos_checkpoint_copy copy;struct mos_data_pin pin;};
/* Bind every live region/mirror to the actual READY Data Image's
 * generation-bearing Object view, then pin that Image through the real CE
 * fence. job and its pin remain stable/disjoint caller-owned storage.
 * Caller still owns/excludes the source-bank writer and mapped snapshot,
 * command/release/channel storage, with its real Image/format/token identity.
 * This is lifetime binding only, not a prefix-key match or a cache hit.
 */
int mos_checkpoint_image_copy_start(struct mos_checkpoint_image_copy *,struct mos_data_image *,
 struct mos_native_channel *,const struct mos_checkpoint_region *,mos_u32 count,
 mos_u64 snapshot,mos_u64 snapshot_bytes,enum mos_checkpoint_direction,
 const struct mos_checkpoint_copy_io *);
int mos_checkpoint_image_copy_poll(struct mos_checkpoint_image_copy *);
void mos_checkpoint_image_copy_cancel(struct mos_checkpoint_image_copy *);
#endif
