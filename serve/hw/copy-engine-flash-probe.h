/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_COPY_ENGINE_FLASH_PROBE_H
#define MODELOS_COPY_ENGINE_FLASH_PROBE_H
/* One-shot host adapter for the existing Flash diagnostic. Include in prefill.c
 * after its chain builders, before prefill_prompt. Call once with PF_MEASURE=0
 * and both existing channels held, before prefill_chunk touches live inputs.
 * The kernels are the existing production dequant/GEMM calls, unchanged.
 */
#include "copy-engine-probe.h"
static int mos_ce_flash_overlap_probe(struct joint_owner *o)
{
    /* Static result retains live tickets after a partial post/poll/timeout.
     * The caller propagates errors, retaining the owner's objects/channels;
     * it must not continue normal prefill or overwrite these pushes on error.
     */
    static struct mos_ce_probe_sample sample;
    struct prefill_path *p = &o->prefill;
    const struct mos_prefill_geometry *g = &mos_prefill_geometry;
    enum { chunk = 2 << 20, pieces = 32 };
    const u64 total = (u64)chunk * pieces;
    struct mos_native_dma copies[pieces];
    int rc;
    if (sample.pending) return -EBUSY;
    if (!p->use_cc) return -ENODEV;
    /* The ring is a named scratch region, disjoint from mixed_h, qkv and
     * dequant scratch in prefill_workspace's carve. No MoE group is active
     * here. Reuse it instead of taking VRAM away from resident Experts.
     * Stage holds uploaded descriptors but GPU compute reads the VRAM list;
     * both engines only READ stage until both tickets complete.
     */
    if (p->stage.bytes < 4ULL * chunk || PF_STAGE_GROUP * p->ring_stride < total)
        return -ENOSPC;
    pr_info("ROLE_CE_OVERLAP_BUFFERS source=%llx+%llu destination=%llx+%llu compute_input=%llx compute_output=%llx dequant_scratch=%llx\n",
        p->stage.va, 4ULL * chunk, p->buf.ring, total,
        p->buf.mixed_h, p->buf.qkv, p->buf.scratch);
    for (u32 i = 0; i < pieces; i++)
        copies[i] = (struct mos_native_dma){p->stage.va + (u64)(i % 4) * chunk,
            p->buf.ring + (u64)i * chunk, p->push.va + PF_SEM_C, chunk, 1};
    /* The first-prompt hook must not charge cold code/cache setup to the
     * solo compute arm. One untimed pair warms both existing paths. */
    for (u32 round = 0; round < 5; round++) {
        u32 warmup = round == 0, cell = round ? round - 1 : 0;
        /* New CPU-built QMDs each time; chain_qmd suppresses every parent
         * release, leaving D=1 only on the tail. Setup/upload is outside time.
         */
        rc = prefill_run_start(o); if (rc) return rc;
        for (u32 i = 0; i < 8; i++) {
            rc = prefill_native(o, PF_WEIGHT(0,ATTN_QKV), p->buf.mixed_h,
                g->n, p->buf.qkv, g->zv + 2 * g->hk * g->s, MOS_PREFILL_CHUNK);
            if (rc) return rc;
        }
        rc = prefill_segment(o); if (rc) return rc;
        rc = prefill_run_copy(o); if (rc) return rc;
        rc = joint_native_wait(o, p->ticket, PF_WAIT_NS); if (rc) return rc;
        size_t words;
        rc = mos_native_dma_batch_pushbuffer(copies, pieces, p->cpush.cpu,
            p->cpush.bytes / sizeof(u32), &words);
        if (rc) return rc;
        struct mos_ce_probe_push compute = {&o->channel, p->push.va + PF_PUSH,
            p->push_words, (u32 *)((u8 *)p->push.cpu + PF_SEM_D), 1};
        struct mos_ce_probe_push copy = {&o->copy_channel, p->cpush.va,
            (u32)words, (u32 *)((u8 *)p->push.cpu + PF_SEM_C), 1};
        u32 arms = warmup ? MOS_CE_PROBE_PAIR :
                   cell == 0 ? MOS_CE_PROBE_COMPUTE :
                   cell == 1 ? MOS_CE_PROBE_COPY : MOS_CE_PROBE_PAIR;
        int first = cell == 3;
        rc = mos_ce_probe_start(&sample, &compute, &copy, arms, first, role_now_ns);
        if (!rc) {
            u64 end = sample.begin_ns + PF_WAIT_NS;
            do {
                rc = mos_ce_probe_poll(&sample, role_now_ns);
                if (!rc) {
                    if (role_now_ns() >= end) { rc = -ETIMEDOUT; break; }
                    role_pause();
                }
            } while (!rc);
            if (rc == 1) rc = 0;
        }
        pr_info("ROLE_CE_OVERLAP warmup=%u cell=%u arms=%u copy_first=%d status=%d compute_token=%x copy_token=%x compute_runlist=%u copy_runlist=%u compute_post_ns=%llu copy_post_ns=%llu compute_done_ns=%llu copy_done_ns=%llu pending=%u post_error=%d bytes=%llu batch=ordered\n",
            warmup, cell, arms, first, rc, o->channel.aliases.token, o->copy_channel.aliases.token,
            mos_ce_probe_runlist(o->channel.aliases.token),
            mos_ce_probe_runlist(o->copy_channel.aliases.token),
            sample.post_ns[0], sample.post_ns[1], sample.done_ns[0], sample.done_ns[1],
            sample.pending, sample.post_error, total);
        if (rc) return rc;
    }
    return 0;
}
#endif
