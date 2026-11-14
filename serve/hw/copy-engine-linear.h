/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_COPY_ENGINE_LINEAR_H
#define MODELOS_COPY_ENGINE_LINEAR_H
/* Owner-polled linear transfer for weights/activation. Include after the
 * platform's u8/u32/u64/size_t and errno definitions. Channel choice belongs
 * to policy: borrow the existing dedicated CE, or a fenced compute channel.
 * This helper encodes through the native DMA API and never sleeps/allocates.
 */
#include "../gpu-native/native.h"

struct mos_ce_linear {
    struct mos_native_channel *channel;
    u64 source, destination, bytes, completed;
    u64 push, release, ticket;
    u32 *commands, *release_cpu;
    u32 chunk_bytes, value;
    int error, cancel;
};

/* A private one-word completion is reused only after its preceding exact
 * ticket retires. It is a CHUNK fence, not an externally waitable whole-move
 * fence. Publish residency or a dependent compute Op only when poll returns 1.
 * Keep the channel lease, complete source/destination mappings, 17 command
 * words and release mapping through success or drained cancellation. On a poll
 * error the ticket remains live: timeout/error never authorizes reclamation.
 */

/* move starts zeroed. Call with a fenced, exclusively borrowed channel, valid
 * disjoint command/release mappings and non-aliasing source/destination
 * extents. The owner retains all of them until completion. An existing live
 * ticket makes reuse busy, including after an error. No runlist is inferred
 * or changed. A zero return means the first chunk is posted, not completed.
 */
int mos_ce_linear_start(struct mos_ce_linear *move,
    struct mos_native_channel *channel, u64 source, u64 destination, u64 bytes,
    u64 push, u32 commands[17], u64 release, u32 *release_cpu, u32 value);

/* One polling pass, at most one new 1 GiB chunk posted. 0=pending, 1=whole
 * move complete, negative=error/cancelled. completed counts only fenced bytes.
 * After cancel(), poll drains the posted chunk before returning -ECANCELED;
 * no later chunk is published. A cancelled partial move is never resident.
 */
int mos_ce_linear_poll(struct mos_ce_linear *move);

void mos_ce_linear_cancel(struct mos_ce_linear *move);
#endif
