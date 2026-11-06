/* SPDX-License-Identifier: MIT */
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
typedef uint8_t u8;
typedef uint32_t u32;
typedef uint64_t u64;
#include "../serve/core/block-ring.h"

int main(void) {
    struct role_block_batch b = {0};
    const u32 chunk = 1U << 20;
    /* Reuse every slot across successive batches, retiring out of order.
     * No early logical completion is permitted. */
    for (unsigned round = 0; round < 4; round++) {
        assert(role_block_begin(&b, 32 * chunk, chunk, 32) == 32);
        assert(role_block_pending(&b) == 32);
        assert(role_block_begin(&b, 512, chunk, 32) == -16);
        for (unsigned i = 0; i < 32; i++) {
            unsigned slot = i ^ 13;
            assert(b.bytes[slot] == chunk);
            assert(role_block_complete(&b, slot * 3, chunk + 1, 0) == (i == 31));
        }
        assert(!b.pending && !b.error);
    }
    assert(role_block_begin(&b, 2 * chunk + 512, chunk, 32) == 3);
    assert(b.bytes[2] == 512);
    assert(role_block_complete(&b, 3, 1, 1) == 0); /* I/O error fences only this DMA. */
    assert(b.error == -5 && role_block_pending(&b) == 2);
    assert(role_block_complete(&b, 3, 1, 1) == -5); /* duplicate */
    assert(role_block_pending(&b) == 2);
    assert(role_block_complete(&b, 0, chunk + 1, 0) == 0);
    assert(role_block_complete(&b, 6, 513, 0) == 1);
    assert(!b.pending && b.error == -5);
    assert(role_block_begin(&b, 512, chunk, 32) == 1);
    for (unsigned i = 0; i < 5; i++) {
        u32 head[] = {1, 96, 0, 0, 0};
        u32 length[] = {513, 513, 514, 1, 513};
        u8 status[] = {0, 0, 0, 0, 255};
        assert(role_block_complete(&b, head[i], length[i], status[i]) == -5);
        assert(b.pending == 1); /* Malformed completion cannot return ownership. */
    }
    assert(role_block_complete(&b, 0, 513, 0) == 1);
    assert(role_block_begin(&b, 0, chunk, 32) == -22);
    assert(role_block_begin(&b, 513, chunk, 32) == -22);
    assert(role_block_begin(&b, chunk + 512, chunk, 1) == -22);
    assert(role_block_begin(&b, 0xfffffe00U, chunk, 32) == -22);
    puts("BLOCK_RING_PASS: 32 requests, out-of-order fences, partial error drain, malformed/duplicate ownership retained");
    return 0;
}
