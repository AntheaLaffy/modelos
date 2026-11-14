/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_IMAGE_PAYLOAD_H
#define MODELOS_IMAGE_PAYLOAD_H
struct mos_native_model_header;
/* The caller retains the immutable expected header, chosen source and RAM
 * object. One progress call performs at most one <=1MiB transport operation.
 * Errors leave the cursor and all borrowed resources owned by the caller. */
struct mos_image_payload_read {u64 cursor;};
int mos_image_payload_poll(struct mos_image_payload_read *,void *,
 const struct mos_native_model_header *,u8 *,u64,
 int (*)(void *,u64,void *,u32));
#endif
