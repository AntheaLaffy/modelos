/* SPDX-License-Identifier: MIT */
/* CPU lease/lifetime fixture: no GPU execution or performance evidence. */
#include <assert.h>
#include <errno.h>
#include <stdint.h>
#include <stddef.h>
typedef uint8_t u8; typedef uint32_t u32; typedef uint64_t u64;
#include "copy-engine-transfer.h"

static u32 index = 2, put = 7, acquires, releases, posts;
static int acquire_rc, init_rc, release_rc, poll_rc;
static u32 commands[17], completion;
static u64 fifo[16];
static u32 userd[64], doorbell[64];
u32 m3_native_copy_channel(void) { return index; }
int m3_native_channel_acquire_on(u32 selected, struct mos_native_aliases *a, u64 *lease)
{
    assert(selected == 2);
    acquires++;
    if (acquire_rc) return acquire_rc;
    *lease = 99;
    *a = (struct mos_native_aliases){fifo, 16, userd, sizeof(userd),
        doorbell, sizeof(doorbell), 0x400d0003};
    return 0;
}
int mos_native_channel_init(struct mos_native_channel *c,
    const struct mos_native_channel_aliases *a)
{
    assert(a->token == 0x400d0003 && a->fifo == fifo && a->userd == userd);
    assert(a->doorbell == doorbell && a->entries == 16);
    if (init_rc) return init_rc;
    c->aliases = *a;
    return 0;
}
u32 mos_native_put(const struct mos_native_channel *c)
{
    assert(c->aliases.token == 0x400d0003);
    return put;
}
int m3_native_channel_release(u64 lease, u32 tail)
{
    assert(lease == 99 && tail == put);
    releases++;
    return release_rc;
}
int mos_native_dma_pushbuffer(const struct mos_native_dma *copy, u32 *out)
{
    assert(out == commands && copy->bytes && copy->bytes <= 1U << 30);
    return 0;
}
int mos_native_post(struct mos_native_channel *c, u64 push, u32 words,
    u32 *release, u32 value, u64 *ticket)
{
    assert(c->aliases.token == 0x400d0003 && push == 0x1000 && words == 17);
    assert(release == &completion && value == 3);
    *ticket = ++posts;
    c->pending_ticket = *ticket;
    return 0;
}
int mos_native_poll(struct mos_native_channel *c, u64 ticket)
{
    assert(c->aliases.token == 0x400d0003 && ticket == posts);
    if (poll_rc == 1) c->pending_ticket = 0;
    return poll_rc;
}
static int start(struct mos_ce_transfer *t, u64 bytes)
{
    return mos_ce_transfer_start(t, 0x100000000ULL, 0x1000000000ULL,
        bytes, 0x1000, commands, 0x2000, &completion, 3);
}
int main(void)
{
    struct mos_ce_transfer t = {0};
    index = ~0U;
    assert(mos_ce_transfer_acquire(&t) == -ENODEV && !t.lease && !acquires);
    index = 2; acquire_rc = -EBUSY;
    assert(mos_ce_transfer_acquire(&t) == -EBUSY && !t.lease);
    assert(start(&t, 1) == -EINVAL && !posts);
    acquire_rc = 0;
    assert(!mos_ce_transfer_acquire(&t) && t.lease && t.initialized);
    u32 acquired = acquires;
    assert(!mos_ce_transfer_acquire(&t) && acquires == acquired);
    assert(!start(&t, (4ULL << 30) + 1));
    assert(mos_ce_transfer_release(&t) == -EBUSY && !releases);
    assert(!mos_ce_transfer_poll(&t) && posts == 1);
    poll_rc = 1;
    for (unsigned i = 0; i < 4; i++) assert(!mos_ce_transfer_poll(&t));
    assert(mos_ce_transfer_poll(&t) == 1 && posts == 5);
    release_rc = -EBUSY;
    assert(mos_ce_transfer_release(&t) == -EBUSY && t.lease && t.initialized);
    release_rc = 0;
    assert(!mos_ce_transfer_release(&t) && !t.lease && !t.initialized);
    assert(!mos_ce_transfer_release(&t));
    /* Poll failure retains the lease until the uncertain ticket drains. */
    assert(!mos_ce_transfer_acquire(&t) && !start(&t, 2ULL << 30));
    poll_rc = -EIO;
    assert(mos_ce_transfer_poll(&t) == -EIO && t.move.ticket);
    mos_ce_transfer_cancel(&t);
    assert(mos_ce_transfer_release(&t) == -EBUSY);
    poll_rc = 1;
    u32 posted = posts;
    assert(mos_ce_transfer_poll(&t) == -EIO && !t.move.ticket && posts == posted);
    assert(!mos_ce_transfer_release(&t));
    /* Cancel drains the current chunk and never starts a second chunk. */
    assert(!mos_ce_transfer_acquire(&t) && !start(&t, 2ULL << 30));
    mos_ce_transfer_cancel(&t);
    posted = posts;
    assert(mos_ce_transfer_poll(&t) == -ECANCELED && posts == posted);
    assert(!mos_ce_transfer_release(&t));
    /* A caller-built batch uses the SAME lease and exact native credit. */
    assert(!mos_ce_transfer_acquire(&t));
    struct mos_native_channel *borrowed = mos_ce_transfer_channel(&t);
    assert(borrowed == &t.channel);
    u64 ticket;
    assert(!mos_native_post(borrowed, 0x1000, 17, &completion, 3, &ticket));
    assert(!t.move.ticket && borrowed->pending_ticket);
    assert(mos_ce_transfer_release(&t) == -EBUSY);
    poll_rc = 0; assert(!mos_native_poll(borrowed, ticket));
    assert(mos_ce_transfer_release(&t) == -EBUSY);
    poll_rc = 1; assert(mos_native_poll(borrowed, ticket) == 1);
    assert(!mos_ce_transfer_release(&t) && !mos_ce_transfer_channel(&t));
    /* A malformed inherited context does not silently return its lease. */
    init_rc = -EINVAL;
    assert(mos_ce_transfer_acquire(&t) == -EINVAL && t.lease && !t.initialized);
    assert(mos_ce_transfer_acquire(&t) == -EINVAL);
    assert(mos_ce_transfer_release(&t) == -EINVAL && t.lease);
    assert(!mos_ce_transfer_channel(&t));
    return 0;
}
