/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_COPY_ENGINE_TRANSFER_H
#define MODELOS_COPY_ENGINE_TRANSFER_H
/* Persistent owner state for borrowing the inherited independent CE. This
 * wraps the existing platform lease, not another engine/channel allocator.
 * Include after platform types, size_t and errno definitions.
 */
#include "../platform/native.h"
#include "copy-engine-linear.h"

struct mos_ce_transfer {
    struct mos_native_channel channel;
    struct mos_ce_linear move;
    u64 lease;
    int initialized;
};

/* No CE or a busy CE is ordinary policy feedback. The owner may choose its
 * compute-channel path ONLY when this returns an error with lease == 0.
 * An initialization failure retains an acquired lease: do not lend it to a
 * different owner or pretend that device recovery has completed.
 */
static inline int mos_ce_transfer_acquire(struct mos_ce_transfer *transfer)
{
    if (!transfer) return -EINVAL;
    if (transfer->lease) return transfer->initialized ? 0 : -EINVAL;
    u32 index = m3_native_copy_channel();
    if (index == ~0U) return -ENODEV;
    struct mos_native_aliases inherited;
    int rc = m3_native_channel_acquire_on(index, &inherited, &transfer->lease);
    if (rc) return rc;
    struct mos_native_channel_aliases aliases = {
        .fifo = inherited.fifo, .entries = inherited.entries,
        .userd = inherited.userd, .userd_bytes = inherited.userd_bytes,
        .doorbell = inherited.doorbell,
        .doorbell_bytes = inherited.doorbell_bytes, .token = inherited.token,
    };
    rc = mos_native_channel_init(&transfer->channel, &aliases);
    if (!rc) transfer->initialized = 1;
    return rc;
}

/* Acquire separately, then start with the owner's mapped command/completion
 * storage. This separation lets policy handle CE contention before publishing
 * an ObjectMemory move. It never borrows or changes the compute channel.
 */
static inline int mos_ce_transfer_start(struct mos_ce_transfer *transfer,
    u64 source, u64 destination, u64 bytes, u64 push, u32 commands[17],
    u64 release, u32 *release_cpu, u32 value)
{
    if (!transfer || !transfer->lease || !transfer->initialized) return -EINVAL;
    return mos_ce_linear_start(&transfer->move, &transfer->channel,
        source, destination, bytes, push, commands, release, release_cpu, value);
}

static inline int mos_ce_transfer_poll(struct mos_ce_transfer *transfer)
{
    if (!transfer || !transfer->lease || !transfer->initialized) return -EINVAL;
    return mos_ce_linear_poll(&transfer->move);
}

static inline void mos_ce_transfer_cancel(struct mos_ce_transfer *transfer)
{
    if (transfer) mos_ce_linear_cancel(&transfer->move);
}

/* Only exact-ticket retirement permits return of the channel. A negative poll
 * with a live ticket must continue to drain (or undergo device recovery).
 * Failed lease return also retains the whole state. Source/destination/MMU
 * lifetime remains the caller's; a returned CE lease is NOT an MMU fence.
 */
static inline int mos_ce_transfer_release(struct mos_ce_transfer *transfer)
{
    if (!transfer) return -EINVAL;
    if (!transfer->lease) return 0;
    if (transfer->move.ticket) return -EBUSY;
    if (!transfer->initialized) return -EINVAL;
    int rc = m3_native_channel_release(transfer->lease,
        mos_native_put(&transfer->channel));
    if (!rc) *transfer = (struct mos_ce_transfer){0};
    return rc;
}
#endif
