/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_COPY_ENGINE_EXPERT_PROBE_H
#define MODELOS_COPY_ENGINE_EXPERT_PROBE_H
/* First-prompt diagnostic: actual RAM-only Expert extents -> named idle ring.
 * Include before prefill_prompt and call before its normal chunk mutation.
 * No allocations, computation, alternate FIFO or parameter variants.
 */
#include "copy-engine-batch.h"
static int mos_ce_flash_expert_measure(struct joint_owner *o, int compare_methods)
{
    enum { pieces = 32 };
    static struct mos_strata_residency *pins[pieces];
    static u32 pinned;
    static u64 ticket;
    struct mos_native_dma copies[pieces];
    struct prefill_path *p = &o->prefill;
    const struct mos_strata_tier_image *image = o->instance.tier.image;
    u64 bytes = 0;
    u32 n = 0;
    int rc = 0;
    if (ticket || pinned) return -EBUSY;
    if (!p->use_cc) return -ENODEV;
    for (u32 l = 10; l < image->layers && n < pieces; l++) {
        for (u32 e = 0; e < image->experts && n < pieces; e++) {
            struct mos_strata_residency *r = o->instance.tier.residency +
                (u64)l * image->experts + e;
            if ((r->flags & MOS_STRATA_GPU) || !(r->flags & MOS_STRATA_RAM) ||
                !r->ram_gpu_va) continue;
            u32 count = image->formats[l].blob_bytes;
            if (!count || count > p->ring_stride) { rc = -ENOSPC; goto out; }
            __atomic_fetch_add(&r->readers, 1, __ATOMIC_RELAXED);
            pins[pinned++] = r;
            copies[n] = (struct mos_native_dma){r->ram_gpu_va,
                p->buf.ring + (u64)n * p->ring_stride,
                p->push.va + PF_SEM_C, count, 1};
            bytes += count;
            pr_info("ROLE_CE_EXPERT_PIECE piece=%u layer=%u expert=%u source=%llx destination=%llx bytes=%u\n",
                n, l, e, copies[n].source, copies[n].destination, count);
            n++;
        }
    }
    if (n != pieces || PF_STAGE_GROUP < pieces) { rc = -ENODATA; goto out; }
    /* Report real source mapping granules, not object-size/alignment guesses.
     * Each containing bank is reported once even if it supplies many pieces.
     */
    for (u32 bank = 0; bank < o->ram_banks; bank++) {
        const struct joint_object *b = o->expert_ram + bank;
        u32 used = 0;
        for (u32 i = 0; i < n; i++)
            if (copies[i].source >= b->va && copies[i].source - b->va <= b->bytes &&
                copies[i].bytes <= b->bytes - (copies[i].source - b->va)) used++;
        if (used)
            pr_info("ROLE_CE_EXPERT_BANK bank=%u pieces=%u va=%llx bytes=%llu granule=%d\n",
                bank, used, b->va, b->bytes, mos_role_gpu_mapping_granule(b->map));
    }
    size_t words;
    if (!compare_methods) {
        rc = mos_native_dma_batch_pushbuffer(copies, n, p->cpush.cpu,
            p->cpush.bytes / sizeof(u32), &words);
        if (rc) goto out;
    }
    for (u32 round = 0; round < (compare_methods ? 4U : 2U); round++) {
        u32 pipelined = compare_methods && (round & 1);
        u32 warmup = compare_methods ? round < 2 : round == 0;
        if (compare_methods) {
            rc = pipelined ? mos_ce_dma_batch_pushbuffer(copies, n, p->cpush.cpu,
                p->cpush.bytes / sizeof(u32), &words) :
                mos_native_dma_batch_pushbuffer(copies, n, p->cpush.cpu,
                    p->cpush.bytes / sizeof(u32), &words);
            if (rc) goto out;
        }
        u64 start = role_now_ns(), elapsed;
        rc = mos_native_post(&o->copy_channel, p->cpush.va, (u32)words,
            (u32 *)((u8 *)p->push.cpu + PF_SEM_C), 1, &ticket);
        if (!rc) {
            do {
                rc = mos_native_poll(&o->copy_channel, ticket);
                if (!rc) {
                    if (role_now_ns() - start >= PF_WAIT_NS) { rc = -ETIMEDOUT; break; }
                    role_pause();
                }
            } while (!rc);
            if (rc == 1) { ticket = 0; rc = 0; }
        }
        elapsed = role_now_ns() - start;
        pr_info("ROLE_CE_EXPERT_COPY warmup=%u status=%d token=%x runlist=%u pieces=%u bytes=%llu elapsed_ns=%llu bytes_per_second=%llu pending=%u batch=%s phase=%s\n",
            warmup, rc, o->copy_channel.aliases.token,
            (o->copy_channel.aliases.token >> 16) & 0x7f, n, bytes, elapsed,
            !rc && elapsed ? bytes * 1000000000ULL / elapsed : 0, !!ticket,
            pipelined ? "fenced_pipeline" : "ordered",
            compare_methods ? "post_prompt" : "pre_prompt");
        if (rc) break;
    }
out:
    /* Timeout/error with an uncertain ticket keeps all source readers pinned.
     * The caller must propagate the error and retain owner/push/ring/channels.
     */
    if (!ticket)
        while (pinned) __atomic_fetch_sub(&pins[--pinned]->readers, 1, __ATOMIC_RELAXED);
    return rc;
}
static int mos_ce_flash_expert_probe(struct joint_owner *o)
{
    return mos_ce_flash_expert_measure(o, 0);
}
/* Call only after first prompt's chunks have completed successfully. Same
 * pinned extents/destination/channel for both modes; each mode warms once. */
static int mos_ce_flash_expert_method_probe(struct joint_owner *o)
{
    return mos_ce_flash_expert_measure(o, 1);
}
#endif
