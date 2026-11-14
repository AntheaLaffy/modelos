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

#include "../mem/state/commit.h"
/* One stable existing ImageCopy child sequences current-map readback and
 * logical state copy. Nonzero versions need independent charged maps, Q8 and
 * Region/CE staging; initial-only activation capacity is not sufficient.
 * source version/bank writer/Image/channel/storage leases remain held until
 * terminal poll/recovery. Physical aliases are excluded by the owner.
 */
struct mos_checkpoint_state_input {
 void *image;struct mos_native_channel *channel;
 struct mos_checkpoint_layout layout;const struct mos_committed_version *version;
 struct mos_checkpoint_q8 *scratch;struct mos_checkpoint_region *regions;
 mos_u32 scratch_capacity,region_capacity;
 void *maps_cpu;mos_u64 maps_va,maps_bytes,snapshot,snapshot_bytes;
 struct mos_checkpoint_copy_io io;mos_u32 direction;
};
struct mos_checkpoint_state_copy {
 struct mos_checkpoint_image_copy transfer;struct mos_checkpoint_state_input input;
 struct mos_committed_version version;struct mos_checkpoint_layout layout;
 mos_u64 payload_bytes;mos_u32 phase,cancel;int error;
};
int mos_checkpoint_state_copy_start(struct mos_checkpoint_state_copy *,
 const struct mos_checkpoint_state_input *);
/* 0 pending, 1 complete ALL fences with unchanged source Commit, negative
 * retains uncertain operands. No terminal snapshot/key receipt before 1. */
int mos_checkpoint_state_copy_poll(struct mos_checkpoint_state_copy *);
void mos_checkpoint_state_copy_cancel(struct mos_checkpoint_state_copy *);
#endif
