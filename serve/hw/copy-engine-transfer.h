/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_COPY_ENGINE_TRANSFER_H
#define MODELOS_COPY_ENGINE_TRANSFER_H
/* Persistent owner state for borrowing the inherited independent CE. This
 * wraps the existing platform lease, not another engine/channel allocator.
 * Include after platform types, size_t and errno definitions.
 */
#include "../../os/platform/native.h"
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
int mos_ce_transfer_acquire(struct mos_ce_transfer *transfer);

/* Borrow for a caller-built native batch; NULL unless acquired/initialized.
 * The owner and operands survive exact native poll. release refuses a live
 * channel credit even when no Linear copy was started. */
struct mos_native_channel *mos_ce_transfer_channel(struct mos_ce_transfer *transfer);

/* Acquire separately, then start with the owner's mapped command/completion
 * storage. This separation lets policy handle CE contention before publishing
 * an ObjectMemory move. It never borrows or changes the compute channel.
 */
int mos_ce_transfer_start(struct mos_ce_transfer *transfer,
    u64 source, u64 destination, u64 bytes, u64 push, u32 commands[17],
    u64 release, u32 *release_cpu, u32 value);

int mos_ce_transfer_poll(struct mos_ce_transfer *transfer);

void mos_ce_transfer_cancel(struct mos_ce_transfer *transfer);

/* Only exact-ticket retirement permits return of the channel. A negative poll
 * with a live ticket must continue to drain (or undergo device recovery).
 * Failed lease return also retains the whole state. Source/destination/MMU
 * lifetime remains the caller's; a returned CE lease is NOT an MMU fence.
 */
int mos_ce_transfer_release(struct mos_ce_transfer *transfer);
#endif
