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
static inline int mos_ce_linear_post(struct mos_ce_linear *move)
{
    u64 left = move->bytes - move->completed;
    move->chunk_bytes = left > (1ULL << 30) ? 1U << 30 : (u32)left;
    struct mos_native_dma copy = { move->source + move->completed,
        move->destination + move->completed, move->release, move->chunk_bytes,
        move->value };
    int rc = mos_native_dma_pushbuffer(&copy, move->commands);
    if (!rc) rc = mos_native_post(move->channel, move->push, 17,
        move->release_cpu, move->value, &move->ticket);
    if (rc) move->error = rc;
    return rc;
}

/* move starts zeroed. Call with a fenced, exclusively borrowed channel, valid
 * disjoint command/release mappings and non-aliasing source/destination
 * extents. The owner retains all of them until completion. An existing live
 * ticket makes reuse busy, including after an error. No runlist is inferred
 * or changed. A zero return means the first chunk is posted, not completed.
 */
static inline int mos_ce_linear_start(struct mos_ce_linear *move,
    struct mos_native_channel *channel, u64 source, u64 destination, u64 bytes,
    u64 push, u32 commands[17], u64 release, u32 *release_cpu, u32 value)
{
    if (!move || !channel || !commands || !release_cpu || !bytes) return -EINVAL;
    if (move->ticket) return -EBUSY;
    /* The complete move, not just one chunk, must be a non-aliasing interval.
     * These are transfer argument bounds; they impose no model/run gate.
     */
    if (!source || !destination || source >= (1ULL << 57) || destination >= (1ULL << 57) ||
        bytes > (1ULL << 57) - source || bytes > (1ULL << 57) - destination ||
        (source < destination + bytes && destination < source + bytes) ||
        !release || (release & 3) || release > (1ULL << 57) - 4 ||
        (source < release + 4 && release < source + bytes) ||
        (destination < release + 4 && release < destination + bytes)) return -EINVAL;
    *move = (struct mos_ce_linear){ .channel = channel, .source = source,
        .destination = destination, .bytes = bytes, .push = push,
        .commands = commands, .release = release, .release_cpu = release_cpu,
        .value = value };
    return mos_ce_linear_post(move);
}

/* One polling pass, at most one new 1 GiB chunk posted. 0=pending, 1=whole
 * move complete, negative=error/cancelled. completed counts only fenced bytes.
 * After cancel(), poll drains the posted chunk before returning -ECANCELED;
 * no later chunk is published. A cancelled partial move is never resident.
 */
static inline int mos_ce_linear_poll(struct mos_ce_linear *move)
{
    if (!move || !move->channel) return -EINVAL;
    if (!move->ticket) {
        if (move->error) return move->error;
        return move->completed == move->bytes ? 1 : -EINVAL;
    }
    int rc = mos_native_poll(move->channel, move->ticket);
    if (rc < 0) { move->error = rc; return rc; }
    if (!rc) return 0;
    move->ticket = 0;
    move->completed += move->chunk_bytes;
    if (move->error) return move->error;
    if (move->cancel) { move->error = -ECANCELED; return move->error; }
    if (move->completed == move->bytes) return 1;
    rc = mos_ce_linear_post(move);
    return rc ? rc : 0;
}

static inline void mos_ce_linear_cancel(struct mos_ce_linear *move)
{
    if (move) move->cancel = 1;
}
#endif
