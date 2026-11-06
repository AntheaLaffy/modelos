/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_BLOCK_RING_H
#define MODELOS_BLOCK_RING_H
/* One model-object transfer, up to 32 disjoint virtio requests. A logical
 * completion is published only after every accepted DMA request has fenced. */
#define ROLE_BLOCK_SLOTS 32U
struct role_block_batch {
    u32 pending, requests;
    u32 bytes[ROLE_BLOCK_SLOTS];
    int error;
};
static unsigned role_block_pending(const struct role_block_batch *b) {
    unsigned n = 0;
    for (u32 bits = b->pending; bits; bits &= bits - 1)
        n++;
    return n;
}
static int role_block_begin(struct role_block_batch *b, u32 bytes, u32 limit,
                            unsigned slots) {
    if (b->pending)
        return -16;
    if (!bytes || !limit || (bytes & 511) || (limit & 511) || !slots ||
        slots > ROLE_BLOCK_SLOTS)
        return -22;
    u64 count = ((u64)bytes + limit - 1) / limit;
    if (count > slots)
        return -22;
    b->requests = count;
    b->error = 0;
    b->pending = count == 32 ? ~0U : (1U << count) - 1;
    for (unsigned i = 0; i < count; i++) {
        b->bytes[i] = bytes > limit ? limit : bytes;
        bytes -= b->bytes[i];
    }
    return count;
}
static int role_block_complete(struct role_block_batch *b, u32 head, u32 bytes,
                               u8 status) {
    unsigned slot = head / 3;
    if (head % 3 || slot >= b->requests || !(b->pending & (1U << slot)) ||
        status > 2 || !bytes || bytes > b->bytes[slot] + 1 ||
        (!status && bytes != b->bytes[slot] + 1))
        return -5; /* Unknown DMA state: keep ownership until reset. */
    if (status)
        b->error = -5;
    b->pending &= ~(1U << slot);
    return !b->pending;
}
#endif
