/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_NATIVE_CONTEXT_H
#define MODELOS_NATIVE_CONTEXT_H
#include <linux/types.h>
/* Offline producer record42. All fields come from the actual newly created
 * RM context, never from a captured model graph. No work has been published;
 * this is an inherited idle compute channel, held until producer VM exit.
 * The consumer still verifies the paired records, mappings, root and cursor.
 */
struct m3_native_context {
    u64 version;
    u64 client, device, subdevice, vas, channel, compute_class, token;
    u64 arena_va, arena_bytes, arena_pages[16];
    u64 fifo_offset, fifo_entries, userd_offset;
    u64 error_va, error_bytes, error_physical;
    u64 doorbell_physical, doorbell_bytes;
    u64 copy_class, copy_handle;
};
#define M3_NATIVE_CONTEXT_VERSION 2
#define M3_NATIVE_COMPUTE_CONTEXTS 2U
#define M3_NATIVE_COPY_CONTEXTS 2U
#define M3_NATIVE_CONTEXTS (M3_NATIVE_COMPUTE_CONTEXTS+M3_NATIVE_COPY_CONTEXTS)
#endif
