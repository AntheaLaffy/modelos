/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_COPY_ENGINE_BATCH_H
#define MODELOS_COPY_ENGINE_BATCH_H
#include "../gpu-native/native.h"
/* A bounded streaming batch: first copy drains preceding CE transfers;
 * independent later copies pipeline. RAW/WAR/WAW dependencies retain a
 * non-pipelined drain before the dependent transfer. All interval validation
 * and the single final SYS release come from the existing Rust encoder.
 * Owners still exclude physical aliases not visible in these VA intervals.
 * UVM turing_ce.c (inherited by Hopper/Blackwell) likewise starts a split copy
 * non-pipelined and makes its later independent pieces pipelined.
 */
static inline int mos_ce_dma_batch_pushbuffer(const struct mos_native_dma *copies,
    size_t count, u32 *out, size_t capacity, size_t *written)
{
    int rc = mos_native_dma_batch_pushbuffer(copies, count, out, capacity, written);
    if (rc) return rc;
    for (size_t i = 1; i < count; i++) {
        const struct mos_native_dma *c = copies + i;
        int dependent = 0;
        /* The encoder already checked these full intervals for overflow. */
        for (size_t j = 0; j < i; j++) {
            const struct mos_native_dma *p = copies + j;
            if ((c->source < p->destination + p->bytes && p->destination < c->source + c->bytes) ||
                (c->destination < p->source + p->bytes && p->source < c->destination + c->bytes) ||
                (c->destination < p->destination + p->bytes && p->destination < c->destination + c->bytes)) {
                dependent = 1;
                break;
            }
        }
        if (!dependent) out[i * 11 + 10] = (out[i * 11 + 10] & ~3U) | 1U;
    }
    return 0;
}
#endif
