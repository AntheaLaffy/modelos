/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_SNAPSHOT_GAPS_H
#define MODELOS_SNAPSHOT_GAPS_H
/* A complete restore writes every imported chunk after zeroing. Zero only
 * the complement of their union: clearing bytes immediately overwritten is
 * unnecessary when all channels are fenced. Chunk copy order is unchanged,
 * including overlapping ranges. No object is published during this pass.
 * The caller has validated every range against this allocation first. */
static u64 mos_snapshot_gap_end(unsigned allocation, u64 cursor, u64 bytes,
                               const struct state_chunk *chunks, unsigned count,
                               u64 *covered) {
    u64 next = bytes;
    *covered = cursor;
    for (unsigned i = 0; i < count; i++) {
        const struct state_chunk *c = &chunks[i];
        if (c->allocation != allocation || !c->bytes)
            continue;
        if (c->offset <= cursor) {
            u64 end = c->offset + c->bytes;
            if (end > *covered)
                *covered = end;
        } else if (c->offset < next)
            next = c->offset;
    }
    return next;
}
#endif
