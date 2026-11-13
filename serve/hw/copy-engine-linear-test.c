/* SPDX-License-Identifier: MIT */
/* CPU lifecycle test; no GPU execution/performance evidence. */
#include <assert.h>
#include <errno.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>
typedef uint8_t u8; typedef uint32_t u32; typedef uint64_t u64;
#include "copy-engine-linear.h"

static struct mos_native_channel channel;
static u32 commands[17], release_word;
static u32 posts, builds, fail_post, fail_build;
static int poll_result;
static u64 ticket_value;
static struct mos_native_dma seen[8];
int mos_native_dma_pushbuffer(const struct mos_native_dma *c, u32 *words)
{
    assert(words == commands && builds < 8);
    seen[builds++] = *c;
    return builds == fail_build ? -EINVAL : 0;
}
int mos_native_post(struct mos_native_channel *c, u64 push, u32 words,
                    u32 *release, u32 value, u64 *ticket)
{
    assert(c == &channel && push == 0x1000 && words == 17);
    assert(release == &release_word && value == 9);
    posts++;
    if (posts == fail_post) return -EIO;
    *release = ~value;
    *ticket = ++ticket_value;
    return 0;
}
int mos_native_poll(struct mos_native_channel *c, u64 ticket)
{
    assert(c == &channel && ticket == ticket_value);
    return poll_result;
}
static void reset(void)
{
    posts = builds = fail_post = fail_build = 0;
    poll_result = 0;
}
static int start(struct mos_ce_linear *m, u64 bytes)
{
    return mos_ce_linear_start(m, &channel, 0x100000000ULL, 0x1000000000ULL,
        bytes, 0x1000, commands, 0x2000, &release_word, 9);
}
int main(void)
{
    struct mos_ce_linear m = {0};
    reset();
    /* A >4 GiB image stays asynchronous, with the exact tail on each chunk. */
    u64 bytes = (4ULL << 30) + 777;
    assert(!start(&m, bytes) && posts == 1 && !m.completed && m.ticket);
    assert(release_word == ~9U && !mos_ce_linear_poll(&m));
    assert(posts == 1 && start(&m, bytes) == -EBUSY);
    poll_result = 1;
    for (u32 i = 0; i < 4; i++) {
        assert(!mos_ce_linear_poll(&m));
        assert(m.completed == (u64)(i + 1) << 30);
        assert(seen[i].source == 0x100000000ULL + ((u64)i << 30));
        assert(seen[i].destination == 0x1000000000ULL + ((u64)i << 30));
        assert(seen[i].bytes == 1U << 30);
    }
    assert(seen[4].bytes == 777 && posts == 5);
    assert(mos_ce_linear_poll(&m) == 1 && m.completed == bytes && !m.ticket);
    assert(mos_ce_linear_poll(&m) == 1 && posts == 5);
    /* Cancellation waits for the posted chunk, then starts no further DMA. */
    reset();
    assert(!start(&m, 2ULL << 30));
    mos_ce_linear_cancel(&m);
    assert(!mos_ce_linear_poll(&m) && m.ticket && posts == 1);
    poll_result = 1;
    assert(mos_ce_linear_poll(&m) == -ECANCELED && !m.ticket);
    assert(m.completed == 1ULL << 30 && posts == 1);
    assert(mos_ce_linear_poll(&m) == -ECANCELED);
    /* A cancel of the last chunk drains without publishing a ready object. */
    reset();
    assert(!start(&m, 777));
    mos_ce_linear_cancel(&m);
    poll_result = 1;
    assert(mos_ce_linear_poll(&m) == -ECANCELED && !m.ticket && m.completed == 777);
    /* An uncertain fence remains owned, even when cancel is requested. */
    reset();
    assert(!start(&m, 2ULL << 30));
    poll_result = -EIO;
    assert(mos_ce_linear_poll(&m) == -EIO && m.ticket && !m.completed);
    mos_ce_linear_cancel(&m);
    assert(start(&m, 2ULL << 30) == -EBUSY);
    poll_result = 1;
    assert(mos_ce_linear_poll(&m) == -EIO && !m.ticket && posts == 1);
    /* Second post failure retains the completed prefix, without a fake tail. */
    reset(); fail_post = 2;
    assert(!start(&m, 2ULL << 30));
    poll_result = 1;
    assert(mos_ce_linear_poll(&m) == -EIO && !m.ticket && m.completed == 1ULL << 30);
    assert(mos_ce_linear_poll(&m) == -EIO && posts == 2);
    /* Reject whole-move aliasing that a per-chunk encoder would miss. */
    reset();
    assert(mos_ce_linear_start(&m, &channel, 0x100000000ULL, 0x140000000ULL,
        2ULL << 30, 0x1000, commands, 0x2000, &release_word, 9) == -EINVAL);
    assert(!builds && !posts);
    /* The final completion word cannot live inside any later chunk. */
    assert(mos_ce_linear_start(&m, &channel, 0x100000000ULL, 0x1000000000ULL,
        2ULL << 30, 0x1000, commands, 0x160000000ULL, &release_word, 9) == -EINVAL);
    assert(!builds && !posts);
    reset(); fail_build = 1;
    assert(start(&m, 1) == -EINVAL && !m.ticket && !posts);
    return 0;
}
