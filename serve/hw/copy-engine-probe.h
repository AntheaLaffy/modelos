/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_COPY_ENGINE_PROBE_H
#define MODELOS_COPY_ENGINE_PROBE_H
/* Host-only GB202 diagnostic. Include after u8/u32/u64/size_t and errno.
 * No allocation, method encoding, device code or alternate FIFO implementation.
 * The caller exclusively borrows both initialized channels and retains every
 * mapping, push, operand and release through its exact tail completion.
 */
#include "../gpu-native/native.h"

enum { MOS_CE_PROBE_COMPUTE = 1, MOS_CE_PROBE_COPY = 2, MOS_CE_PROBE_PAIR = 3 };
struct mos_ce_probe_push {
    struct mos_native_channel *channel;
    u64 address;
    u32 words;
    u32 *release;
    u32 value;
};
struct mos_ce_probe_sample {
    struct mos_ce_probe_push op[2];
    u64 ticket[2], begin_ns, post_ns[2], done_ns[2];
    u32 posted, pending;
    int post_error;
};
typedef u64 (*mos_ce_probe_clock)(void);

/* Observation only. Submission always uses the original RM-returned token.
 * dev_vm.h GB202: runlist-doorbell bit30, runlist22:16, channel11:0.
 */
static inline u32 mos_ce_probe_runlist(u32 token) { return (token >> 16) & 0x7f; }

/* sample starts zeroed, and may be reused only with pending==0. compute/copy
 * pushes use independent release words and disjoint command/data storage. The
 * COMPUTE tail must be the ONLY writer of its expected completion value;
 * earlier QMDs must not publish it. A ready USERD cursor is not a tail fence.
 *
 * arms selects solo compute, solo copy or the pair. copy_first selects posting
 * order within a pair. clock is one monotonic host nanosecond clock. Timings
 * include submission and polling; they are not GPU timestamp intervals.
 *
 * A post error can leave one live ticket: inspect sample.pending and poll it
 * before reuse/lease return. No error/timeout here releases any owner resource.
 */
static inline int mos_ce_probe_start(struct mos_ce_probe_sample *sample,
    const struct mos_ce_probe_push *compute, const struct mos_ce_probe_push *copy,
    u32 arms, int copy_first, mos_ce_probe_clock clock)
{
    if (!sample || !compute || !copy || !clock || !arms || arms > MOS_CE_PROBE_PAIR)
        return -EINVAL;
    if (sample->pending) return -EBUSY;
    if (!compute->channel || !copy->channel || compute->channel == copy->channel ||
        !compute->release || !copy->release || compute->release == copy->release)
        return -EINVAL;
    u32 ct = compute->channel->aliases.token, dt = copy->channel->aliases.token;
    if (!(ct & (1U << 30)) || !(dt & (1U << 30)) ||
        mos_ce_probe_runlist(ct) == mos_ce_probe_runlist(dt))
        return -EINVAL;
    /* Copy before clearing sample: callers may reuse sample.op descriptors. */
    struct mos_ce_probe_push ops[2] = { *compute, *copy };
    *sample = (struct mos_ce_probe_sample){ .op = { ops[0], ops[1] } };
    sample->begin_ns = clock();
    for (u32 n = 0; n < 2; n++) {
        u32 i = copy_first ? 1 - n : n, bit = 1U << i;
        if (!(arms & bit)) continue;
        const struct mos_ce_probe_push *p = &sample->op[i];
        int rc = mos_native_post(p->channel, p->address, p->words, p->release,
                                 p->value, &sample->ticket[i]);
        if (rc) { sample->post_error = rc; return rc; }
        sample->posted |= bit;
        sample->pending |= bit;
        sample->post_ns[i] = clock() - sample->begin_ns;
    }
    return 0;
}

/* One fair polling pass; no sleep or unbounded loop. 0=pending, 1=all posted
 * tickets completed, negative=error. Keep post_error in the result even after
 * its surviving ticket drains. Poll errors retain the affected pending bit.
 * An unsigned comparison with the release word is deliberately never used:
 * mos_native_post writes ~value there while a submission is pending.
 */
static inline int mos_ce_probe_poll(struct mos_ce_probe_sample *sample,
                                    mos_ce_probe_clock clock)
{
    if (!sample || !clock || !sample->posted) return -EINVAL;
    int error = 0;
    for (u32 i = 0; i < 2; i++) {
        u32 bit = 1U << i;
        if (!(sample->pending & bit)) continue;
        int rc = mos_native_poll(sample->op[i].channel, sample->ticket[i]);
        if (rc == 1) {
            sample->done_ns[i] = clock() - sample->begin_ns;
            sample->pending &= ~bit;
        } else if (rc < 0 && !error) error = rc;
    }
    return error ? error : sample->pending ? 0 : 1;
}
#endif
