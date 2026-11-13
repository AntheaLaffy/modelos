/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_NATIVE_CHANNEL_H
#define MODELOS_NATIVE_CHANNEL_H
#include <linux/types.h>
/* Bounded model-data activation staging; retain reader and Objects through
 * the last using copy fence. This port is driven by its serialized owner. */
struct mos_object_id;
int role_native_image_source_next(u32 after,u64 descriptor[3]);
int role_native_image_stream_open_for(u32 slot,void **reader,u64 *bytes);
int role_image_source_acquire(u32 slot,struct mos_object_id *,u64 *bytes);
int role_image_source_put(u32 slot);
int role_image_source_release(u32 slot);
int role_native_image_stream_open(void **reader,u64 *bytes);
int role_native_image_stream_read(void *reader,u64 offset,void *destination,u32 bytes);
int role_native_image_stream_close(void *reader);
/* repr(C) counterpart of gpu-native::channel::Aliases on x86-64. */
struct mos_native_aliases {
    u64 *fifo;
    u32 entries;
    u32 *userd;
    size_t userd_bytes;
    u32 *doorbell;
    size_t doorbell_bytes;
    u32 token;
};
/* Owner only, after all captured work is fenced. The inherited channel must
 * be idle; captured submissions are rejected while this exclusive lease lives.
 * Acquisition checks the per-channel completion ledger against every posted
 * tail and live GPPut. USERD GPGet writeback is not a work-completion fence.
 * It changes no producer cursor. It returns a generation-bearing
 * handoff lease; this is distinct from the native Op's completion ticket. */
int m3_native_channel_acquire(struct mos_native_aliases *aliases, u64 *lease);
/* The same lease on one of the producer's idle channels (0 is the first; the
 * captured path lends one). An Instance keeps one channel, so another
 * Instance's work on its own channel is time-sliced with it. */
int m3_native_channel_acquire_on(u32 channel, struct mos_native_aliases *aliases, u64 *lease);
u32 m3_native_channel_count(void);   /* compute channels */
u32 m3_native_copy_channel(void);    /* the copy-engine channel's index for m3_native_channel_acquire_on, ~0U if none */
/* Return only after every native Op/release is complete. Adopt the native
 * producer's ring index before allowing captured work to resume. Busy/error
 * retains exclusive ownership; neither a timeout nor a stale lease frees it. */
int m3_native_channel_release(u64 lease, u32 put);
/* Device context provenance advances after every successful native lease
 * return, across Instances. A captured owner compares this before reuse;
 * a native FIFO tail still does not establish a model completion fence. */
u64 m3_native_channel_epoch(void);
/* All Program producers advance this provenance, including captured work.
 * A native Model may reuse register bindings only across its own fenced
 * channel return and reacquisition with this epoch unchanged. */
u64 m3_gpu_context_epoch(void);
/* The same provenance for one channel's register bindings: it advances when
 * that channel's lease returns or any captured Program runs. */
u64 m3_gpu_context_epoch_on(u32 channel);


/* Existing PTIMER clock in device nanoseconds; zero means unavailable. */
u64 mos_gpu_clock(void);
#endif
