/* SPDX-License-Identifier: MIT */
/* CPU contract test of the actual helper with asynchronous channel API doubles.
 * No GPU commands execute here; this is not overlap/performance evidence. */
#include <assert.h>
#include <errno.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>
typedef uint8_t u8; typedef uint32_t u32; typedef uint64_t u64;
#include "copy-engine-probe.h"

static u64 time_ns;
static u64 now(void) { return ++time_ns; }
static struct mos_native_channel channel[2];
static u32 release_word[2], posts, post_order[2], fail_post, fail_poll;
static u64 expected[2];
static int ready[2];
int mos_native_post(struct mos_native_channel *c, u64 push, u32 words,
                    u32 *release, u32 value, u64 *ticket)
{
    u32 i = (u32)(c - channel);
    assert(i < 2 && push == 0x1000 + 0x1000 * i && words == 8 + i);
    assert(release == &release_word[i] && value == 1);
    assert(posts < 2);
    post_order[posts++] = i;
    if (posts == fail_post) return -EIO;
    *release = ~value; /* This must not look complete to the helper. */
    *ticket = expected[i] = 101 + i;
    return 0;
}
int mos_native_poll(struct mos_native_channel *c, u64 ticket)
{
    u32 i = (u32)(c - channel);
    assert(i < 2 && ticket == expected[i]);
    if (fail_poll == i + 1) return -EIO;
    return ready[i];
}
static void reset(void)
{
    posts = fail_post = fail_poll = 0;
    ready[0] = ready[1] = 0;
    channel[0].aliases.token = 0x40000002;
    channel[1].aliases.token = 0x400d0003;
}
int main(void)
{
    struct mos_ce_probe_push op[2] = {
        { &channel[0], 0x1000, 8, &release_word[0], 1 },
        { &channel[1], 0x2000, 9, &release_word[1], 1 }
    };
    struct mos_ce_probe_sample s = {0};
    reset();
    assert(mos_ce_probe_runlist(channel[0].aliases.token) == 0);
    assert(mos_ce_probe_runlist(channel[1].aliases.token) == 13);
    channel[1].aliases.token = 0x40000003;
    assert(mos_ce_probe_start(&s, op, op+1, MOS_CE_PROBE_PAIR, 0, now) == -EINVAL);
    assert(posts == 0);
    reset();
    for (u32 first = 0; first < 2; first++) {
        reset();
        assert(!mos_ce_probe_start(&s, op, op+1, MOS_CE_PROBE_PAIR, first, now));
        assert(posts == 2 && post_order[0] == first && post_order[1] == 1-first);
        assert(s.posted == 3 && s.pending == 3 && s.post_ns[first] < s.post_ns[1-first]);
        assert(release_word[0] == 0xfffffffe && release_word[1] == 0xfffffffe);
        assert(!mos_ce_probe_poll(&s, now) && s.pending == 3);
        assert(mos_ce_probe_start(&s, op, op+1, MOS_CE_PROBE_PAIR, 0, now) == -EBUSY);
        /* Copy finishes while compute still runs. Preserve its first time. */
        ready[1] = 1;
        assert(!mos_ce_probe_poll(&s, now) && s.pending == 1);
        u64 copy_done = s.done_ns[1];
        assert(copy_done && !s.done_ns[0]);
        ready[0] = 1;
        assert(mos_ce_probe_poll(&s, now) == 1 && !s.pending);
        assert(s.done_ns[1] == copy_done && s.done_ns[0] > copy_done);
    }
    /* Each solo arms just its channel and can reuse descriptors in sample. */
    for (u32 arm = 1; arm <= 2; arm++) {
        reset();
        assert(!mos_ce_probe_start(&s, op, op+1, arm, 0, now));
        assert(posts == 1 && s.pending == arm);
        ready[0] = ready[1] = 1;
        assert(mos_ce_probe_poll(&s, now) == 1);
        reset();
        assert(!mos_ce_probe_start(&s, s.op, s.op+1, arm, 1, now));
        ready[0] = ready[1] = 1;
        assert(mos_ce_probe_poll(&s, now) == 1);
    }
    /* Second post fails: the first ticket remains owned and drainable. */
    reset(); fail_post = 2;
    assert(mos_ce_probe_start(&s, op, op+1, MOS_CE_PROBE_PAIR, 0, now) == -EIO);
    assert(s.pending == 1 && s.posted == 1 && s.post_error == -EIO);
    assert(!mos_ce_probe_poll(&s, now));
    ready[0] = 1;
    assert(mos_ce_probe_poll(&s, now) == 1 && !s.pending && s.post_error == -EIO);
    /* First post fails: no work exists and sample can be reused. */
    reset(); fail_post = 1;
    assert(mos_ce_probe_start(&s, op, op+1, MOS_CE_PROBE_PAIR, 1, now) == -EIO);
    assert(!s.pending && !s.posted && s.post_error == -EIO);
    /* Poll failure on one channel still observes the other channel's tail. */
    reset();
    assert(!mos_ce_probe_start(&s, op, op+1, MOS_CE_PROBE_PAIR, 0, now));
    fail_poll = 1; ready[1] = 1;
    assert(mos_ce_probe_poll(&s, now) == -EIO && s.pending == 1 && s.done_ns[1]);
    assert(mos_ce_probe_start(&s, op, op+1, MOS_CE_PROBE_PAIR, 1, now) == -EBUSY);
    fail_poll = 0; ready[0] = 1;
    assert(mos_ce_probe_poll(&s, now) == 1 && !s.pending);
    return 0;
}
