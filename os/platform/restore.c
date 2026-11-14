#include "platform.h"
#include "native.h"
#include "objects.h"
#include "../../serve/hw/m3/runtime.h"
// SPDX-License-Identifier: MIT
// Canonical CPU restore/submission adapter. GPU bytes stay in generated data headers.
typedef u32 NvU32;
typedef u64 NvU64;
typedef u32 NvHandle;
typedef int NV_STATUS;
#define NV_OK 0
#define NV_ERR_TIMEOUT (-ETIMEDOUT)
#define NV_ERR_INVALID_DATA (-EIO)
#define NV_ERR_INVALID_ARGUMENT (-EINVAL)
#define NV_ERR_INVALID_ADDRESS (-EFAULT)
#define NV_ERR_INVALID_OBJECT_HANDLE (-ENOENT)
#define NV_ERR_NO_MEMORY (-ENOMEM)
#define NV_ERR_NOT_SUPPORTED (-EOPNOTSUPP)
/* This translation unit copies only captured allocation contents (WB host
 * memory or WC BAR memory), never register banks. Keep narrow/unaligned ends
 * on the architecture IO helper and use qwords for the aligned memory body.
 * Existing publication fences still order these writes before GPU submission.
 */
static void state_copy_to_memory(volatile void __iomem *to, const void *from, size_t bytes) {
    size_t head = min_t(size_t, -(unsigned long)to & 7, bytes);
    if (head) {
        memcpy_toio(to, from, head);
        to = (char __iomem *)to + head;
        from = (const char *)from + head;
        bytes -= head;
    }
    size_t words = bytes / 8;
    asm volatile("rep movsq" : "+D"(to), "+S"(from), "+c"(words) :: "memory");
    if (bytes & 7)
        memcpy_toio(to, from, bytes & 7);
}
#define memcpy_toio state_copy_to_memory
struct l1_context {
    void *doorbell;
};
struct state_allocation {
    NvU32 cls, client, device, old_memory;
    unsigned char params[128];
};
struct state_mapping {
    NvU32 allocation;
    NvU64 va, bytes, offset;
};
struct state_chunk {
    NvU32 allocation;
    NvU64 offset, source, bytes;
};
struct state_channel {
    NvU32 old_handle, fifo_allocation, userd_allocation;
    NvU64 fifo_offset, userd_offset;
    NvU32 entries;
};
struct state_submission {
    NvU32 channel, first, chunks;
    NvU64 entries_source;
    NvU32 entries, completion_allocation;
    NvU64 completion_offset, completion_source;
    NvU32 completion_value, setup, gpu_first, gpu_count;
};
struct state_input {
    NvU32 allocation;
    NvU64 offset;
};
struct state_gpu_completion {
    NvU32 allocation;
    NvU64 offset, source, value;
    NvU32 reset;
};
/* Optional service accounting. Submission bytes and ordering are unchanged. */
static struct {
    bool enabled, valid, backend_clock;
    u64 launch_ns, first_gpu, last_gpu;
    void *timer;
} state_profile;
static u64 state_gpu_time(struct l1_context *c) {
    if (!state_profile.timer)
        return 0;
    u32 high, low, again;
    do {
        high = readl((char __iomem *)state_profile.timer + 0x84);
        low = readl((char __iomem *)state_profile.timer + 0x80);
        again = readl((char __iomem *)state_profile.timer + 0x84);
    } while (high != again);
    return ((u64)(high & 0x1fffffff) << 32) | (low & 0xffffffe0);
}
u64 mos_gpu_clock(void) { return state_gpu_time(NULL); }
struct state_resource {
    NvU32 old_handle, parent, cls, size;
    unsigned char params[376];
};
struct state_control {
    NvU32 object, command, size;
    unsigned char params[8];
};
#include "state-data.h"
#ifndef STATE_INPUT_RECORDS
#define STATE_INPUT_RECORDS 0
#endif
#ifndef STATE_IMAGE_BYTES
#define STATE_IMAGE_BYTES STATE_PAYLOAD_BYTES
#endif
static struct {
    NvHandle handle;
    void *cpu;
    NvU64 bytes;
} state_memory[ARRAY_SIZE(state_allocations)];
static NvU32 state_tokens[ARRAY_SIZE(state_resources)];
static bool state_queue_allocation(unsigned allocation) {
    for (unsigned i = 0; i < ARRAY_SIZE(state_channels); i++)
        if (state_channels[i].fifo_allocation == allocation ||
            state_channels[i].userd_allocation == allocation)
            return true;
    return false;
}
#include "../../serve/gpu-l1/generic/snapshot.h"
static NV_STATUS state_copy_snapshot(void *source, bool keep_queues) {
    u64 start = role_now_ns(), zero_bytes = 0, copy_bytes = 0;
    for (unsigned i = 0; i < ARRAY_SIZE(state_chunks); i++) {
        const struct state_chunk *p = &state_chunks[i];
        if (p->allocation >= ARRAY_SIZE(state_memory) ||
            p->offset > state_memory[p->allocation].bytes ||
            p->bytes > state_memory[p->allocation].bytes-p->offset)
            return NV_ERR_INVALID_ARGUMENT;
    }
    for (unsigned i = 0; i < ARRAY_SIZE(state_allocations); i++) {
        if (keep_queues && state_queue_allocation(i))
            continue;
        for (u64 cursor = 0; cursor < state_memory[i].bytes;) {
            u64 covered;
            u64 next = mos_snapshot_gap_end(i, cursor, state_memory[i].bytes,
                                           state_chunks, ARRAY_SIZE(state_chunks), &covered);
            if (covered > cursor) {
                cursor = covered;
                continue;
            }
            zero_bytes += next-cursor;
            while (cursor < next) {
                u64 n = min_t(u64, 0x10000, next-cursor);
                memset_io((char __iomem *)state_memory[i].cpu+cursor, 0, n);
                cursor += n;
                cond_resched();
            }
        }
        pr_info("IMAGE_ZERO_DONE allocation=%u\n", i);
    }
    u64 zero_end = role_now_ns();
    for (unsigned i = 0; i < ARRAY_SIZE(state_chunks); i++) {
        const struct state_chunk *p = &state_chunks[i];
        if (keep_queues && state_queue_allocation(p->allocation))
            continue;
        if (p->offset + p->bytes > state_memory[p->allocation].bytes)
            return NV_ERR_INVALID_ARGUMENT;
        copy_bytes += p->bytes;
        for (NvU64 n = 0; n < p->bytes; n += 0x10000) {
            memcpy_toio((char __iomem *)state_memory[p->allocation].cpu + p->offset + n,
                        (char *)source + p->source + n, min_t(NvU64, 0x10000, p->bytes - n));
            cond_resched();
        }
    }
    wmb();
    pr_info("ROLE_RESTORE_COPY zero_bytes=%llu zero_ns=%llu copy_bytes=%llu copy_ns=%llu\n",
            zero_bytes, zero_end-start, copy_bytes, role_now_ns()-zero_end);
    return NV_OK;
}
#if STATE_HAS_SUBMISSIONS
static NvU32 state_put[ARRAY_SIZE(state_channels)];
/* A USERD fetch cursor is not a work-completion fence and need not be freshly
 * written back. Record completion of the exact published tail instead. */
static NvU32 state_fenced[ARRAY_SIZE(state_channels)];
#include "../../serve/gpu-l1/generic/setup.h"
/* Check the exact GPFIFO-reachable bytes, not an unrelated stream chunk.
 * Setup publications copy these command bytes and their release words before
 * posting. With register-only work proven, generic_attach can perform the
 * sole complete snapshot restore AFTER the setup fences. */
static bool state_setup_register_only(const u8 *source) {
    bool bound[ARRAY_SIZE(state_channels)] = {0};
    for (unsigned i = 0; i < ARRAY_SIZE(state_submissions); i++) {
        const struct state_submission *s = &state_submissions[i];
        if (!s->setup)
            continue;
        unsigned channel;
        for (channel = 0; channel < ARRAY_SIZE(state_channels); channel++)
            if (state_channels[channel].old_handle == s->channel)
                break;
        if (channel == ARRAY_SIZE(state_channels) || !s->entries ||
            s->entries_source > STATE_IMAGE_BYTES ||
            (u64)s->entries * 8 > STATE_IMAGE_BYTES-s->entries_source ||
            s->first > ARRAY_SIZE(state_stream_chunks) ||
            s->chunks > ARRAY_SIZE(state_stream_chunks)-s->first)
            return false;
        for (unsigned n = 0; n < s->entries; n++) {
            u64 entry = get_unaligned_le64(source+s->entries_source+(u64)n*8);
            u64 va = entry & ((1ULL << 40)-4), bytes = (entry >> 42)*4;
            bool covered = false;
            if (!bytes || entry & 3)
                return false;
            for (unsigned m = 0; m < ARRAY_SIZE(state_mappings); m++) {
                const struct state_mapping *mapping = &state_mappings[m];
                if (va < mapping->va || va-mapping->va > mapping->bytes ||
                    bytes > mapping->bytes-(va-mapping->va))
                    continue;
                u64 offset = mapping->offset + va-mapping->va;
                if (offset < mapping->offset)
                    return false;
                for (unsigned c = 0; c < s->chunks; c++) {
                    const struct state_chunk *chunk = &state_stream_chunks[s->first+c];
                    if (chunk->allocation != mapping->allocation || offset < chunk->offset ||
                        offset-chunk->offset > chunk->bytes ||
                        bytes > chunk->bytes-(offset-chunk->offset))
                        continue;
                    u64 from = chunk->source + offset-chunk->offset;
                    if (from < chunk->source || from > STATE_IMAGE_BYTES ||
                        bytes > STATE_IMAGE_BYTES-from ||
                        !mos_setup_registers(source+from, bytes, &bound[channel]))
                        return false;
                    covered = true;
                    break;
                }
                if (covered)
                    break;
            }
            if (!covered)
                return false;
        }
    }
    return true;
}
/* The producer records two compute TSGs and two independent copy TSGs. Each has
 * its own exclusive lease, completion ledger and register-binding epoch; the
 * captured path's single borrowed channel uses slot 0. */
#define NATIVE_CHANNELS M3_NATIVE_CONTEXTS
#define NATIVE_COMPUTE_CHANNELS M3_NATIVE_COMPUTE_CONTEXTS
static bool native_channel_held[NATIVE_CHANNELS];
static u32 native_channel_index;
static u64 native_channel_lease[NATIVE_CHANNELS], next_native_lease;
static u64 native_context_epoch, program_context_epoch, channel_context_epoch[NATIVE_CHANNELS];
u64 m3_gpu_context_epoch(void) {return program_context_epoch;}
u64 m3_gpu_context_epoch_on(u32 channel) {
    return channel < NATIVE_CHANNELS ? channel_context_epoch[channel] : ~0ULL;
}
static void program_context_changed(void) {
    if (program_context_epoch != ~0ULL) program_context_epoch++;
    for (unsigned i = 0; i < NATIVE_CHANNELS; i++)
        if (channel_context_epoch[i] != ~0ULL) channel_context_epoch[i]++;
}
u64 m3_native_channel_epoch(void) {return native_context_epoch;}
static void native_channel_returned(u32 channel) {
    native_channel_held[channel] = false;
    if (program_context_epoch != ~0ULL) program_context_epoch++;
    if (channel_context_epoch[channel] != ~0ULL) channel_context_epoch[channel]++;
    /* Saturation is safe: captured owners always restore at the sentinel. */
    if (native_context_epoch != ~0ULL) native_context_epoch++;
}

static bool native_context_ready;
static u32 native_context_count;
static struct mos_native_aliases native_context_aliases[NATIVE_CHANNELS];
static u32 native_context_fenced_put[NATIVE_CHANNELS];
bool m3_native_channel_in_use(void) {
    for (unsigned i = 0; i < NATIVE_CHANNELS; i++)
        if (native_channel_held[i])
            return true;
    return false;
}
u32 m3_native_channel_count(void) { return native_context_ready ? (native_context_count < NATIVE_COMPUTE_CHANNELS ? native_context_count : NATIVE_COMPUTE_CHANNELS) : 1; }
/* Return an available independent copy channel. Exact leases serialize this
 * owner loop; the caller still acquires the returned index before publishing. */
u32 m3_native_copy_channel(void) {
    if(native_context_ready)
        for(u32 i=NATIVE_COMPUTE_CHANNELS;i<native_context_count;i++)
            if(!native_channel_held[i])return i;
    return ~0U;
}
static void state_prepare_counters(void *source) {
    for (unsigned i = 0; i < ARRAY_SIZE(state_counter_resets); i++) {
        const struct state_chunk *p = &state_counter_resets[i];
        memcpy_toio((char __iomem *)state_memory[p->allocation].cpu + p->offset,
                    (char *)source + p->source, p->bytes);
    }
    wmb();
}
static void generic_indices_written(unsigned allocation, NvU64 offset, NvU64 bytes);
/* Recorded CPU-visible pages also contain GPU-written progress fields.
 * Those fields keep live ownership until the next program boundary. */
static void state_copy_host_chunk(void *source, const struct state_chunk *p) {
    generic_indices_written(p->allocation, p->offset, p->bytes);
    NvU64 begin = p->offset, end = p->offset + p->bytes;
    for (unsigned i = 0; i < ARRAY_SIZE(state_counter_resets); i++) {
        const struct state_chunk *counter = &state_counter_resets[i];
        if (counter->allocation != p->allocation || counter->offset >= end ||
            counter->offset + counter->bytes <= begin)
            continue;
        NvU64 stop = max(begin, min(end, counter->offset));
        if (stop > begin)
            memcpy_toio((char __iomem *)state_memory[p->allocation].cpu + begin,
                        (char *)source + p->source + begin - p->offset, stop - begin);
        begin = max(begin, min(end, counter->offset + counter->bytes));
    }
    if (end > begin)
        memcpy_toio((char __iomem *)state_memory[p->allocation].cpu + begin,
                    (char *)source + p->source + begin - p->offset, end - begin);
}
struct state_pending {
    const struct state_submission *submission;
    void __iomem *completion;
    NvU64 deadline, gpu_start;
    NvU32 channel, put;
};
static NV_STATUS state_submit_prepared(struct l1_context *c, void *source,
                                       const struct state_submission *s, bool copy_payload,
                                       struct state_pending *pending) {
    if (m3_native_channel_in_use())
        return -EBUSY;
    u64 profile_start = state_profile.enabled ? ktime_get_ns() : 0, gpu_start = 0;
    unsigned channel;
    NvU32 token = 0;
    for (channel = 0; channel < ARRAY_SIZE(state_channels); channel++)
        if (state_channels[channel].old_handle == s->channel)
            break;
    if (channel == ARRAY_SIZE(state_channels))
        return NV_ERR_INVALID_OBJECT_HANDLE;
    const struct state_channel *q = &state_channels[channel];
    for (unsigned i = 0; i < ARRAY_SIZE(state_resources); i++)
        if (state_resources[i].old_handle == s->channel)
            token = state_tokens[i];
    if (!token)
        return NV_ERR_INVALID_DATA;
    for (unsigned i = 0; copy_payload && i < s->chunks; i++) {
        const struct state_chunk *p = &state_stream_chunks[s->first + i];
        if (state_queue_allocation(p->allocation))
            continue;
        if (p->offset + p->bytes > state_memory[p->allocation].bytes)
            return NV_ERR_INVALID_ARGUMENT;
        state_copy_host_chunk(source, p);
    }
    void __iomem *completion =
        (char __iomem *)state_memory[s->completion_allocation].cpu + s->completion_offset;
    for (unsigned i = 0; i < s->gpu_count; i++) {
        const struct state_gpu_completion *g = &state_gpu_completions[s->gpu_first + i];
        if (g->reset)
            memcpy_toio((char __iomem *)state_memory[g->allocation].cpu + g->offset,
                        (char *)source + g->source, 8);
    }
    /* Restore the observed pre-publication GPU-written counter bytes. */
    memcpy_toio(completion, (char *)source + s->completion_source, 16);
    for (unsigned i = 0; i < s->entries; i++) {
        NvU32 slot = state_put[channel]++ % q->entries;
        memcpy_toio((char __iomem *)state_memory[q->fifo_allocation].cpu + q->fifo_offset +
                        8ULL * slot,
                    (char *)source + s->entries_source + 8ULL * i, 8);
    }
    if (state_profile.enabled && !state_profile.backend_clock) {
        gpu_start = state_gpu_time(c);
        if (!state_profile.first_gpu)
            state_profile.first_gpu = gpu_start;
    }
    wmb();
    writel(state_put[channel] % q->entries,
           (char __iomem *)state_memory[q->userd_allocation].cpu + q->userd_offset + 0x8c);
    wmb();
    program_context_changed();
    writel(token, (char __iomem *)c->doorbell + 0x90);
    if (state_profile.enabled)
        state_profile.launch_ns += ktime_get_ns() - profile_start;
    pending->submission = s;
    pending->completion = completion;
    pending->gpu_start = gpu_start;
    pending->deadline = ktime_get_ns() + 5ULL * NSEC_PER_SEC;
    pending->channel = channel;
    pending->put = state_put[channel];
    return NV_OK;
}
/* A single observation, with the same recorded completion fence as replay.
 * A root completion alone is insufficient when the graph has other channels. */
static NV_STATUS state_fence_timeout(const struct state_pending *pending) {
    const struct state_submission *s = pending->submission;
    pr_err("IMAGE_FENCE_TIMEOUT channel=%u root=%08x expected=%08x gpu_counters=%u\n",
           s->channel, readl(pending->completion), s->completion_value, s->gpu_count);
    for (unsigned i = 0; i < s->gpu_count; i++) {
        const struct state_gpu_completion *g = &state_gpu_completions[s->gpu_first + i];
        pr_err("IMAGE_FENCE_COUNTER allocation=%u offset=%llu value=%llu expected=%llu\n",
               g->allocation, g->offset,
               readq((char __iomem *)state_memory[g->allocation].cpu + g->offset), g->value);
    }
    return NV_ERR_TIMEOUT;
}
static NV_STATUS state_poll_prepared(struct state_pending *pending, bool *done) {
    const struct state_submission *s = pending->submission;
    *done = false;
    if (readl(pending->completion) != s->completion_value) {
        return ktime_get_ns() < pending->deadline ? NV_OK : state_fence_timeout(pending);
    }
    dma_rmb();
    for (unsigned i = 0; i < s->gpu_count; i++) {
        const struct state_gpu_completion *g = &state_gpu_completions[s->gpu_first + i];
        void __iomem *counter = (char __iomem *)state_memory[g->allocation].cpu + g->offset;
        if (readq(counter) != g->value)
            return ktime_get_ns() < pending->deadline ? NV_OK : state_fence_timeout(pending);
    }
    dma_rmb();
    if (state_profile.enabled && !state_profile.backend_clock) {
        u64 timestamp = readq((char __iomem *)pending->completion + 8);
        state_profile.last_gpu = timestamp;
        if (timestamp < pending->gpu_start ||
            timestamp - pending->gpu_start > 5ULL * NSEC_PER_SEC)
            state_profile.valid = false;
    }
    state_fenced[pending->channel] = pending->put;
    *done = true;
    return NV_OK;
}
static NV_STATUS state_replay_prepared(struct l1_context *c, void *source,
                                       const struct state_submission *s, bool copy_payload) {
    struct state_pending pending;
    bool done = false;
    NV_STATUS status = state_submit_prepared(c, source, s, copy_payload, &pending);
    if (status != NV_OK)
        return status;
    while (!done) {
        status = state_poll_prepared(&pending, &done);
        if (status != NV_OK)
            return status;
        if (!done) {
            cpu_relax();
            cond_resched();
        }
    }
    return NV_OK;
}
static NV_STATUS state_replay_submission(struct l1_context *c, void *source,
                                         const struct state_submission *s) {
    return state_replay_prepared(c, source, s, true);
}
#endif
#include "generic-engine.h"

struct m3_alias {
    u64 physical, bytes;
    unsigned cls;
};
#include "bringup-aliases.h"
static bool m3_bar_range(struct pci_dev *gpu, u64 pa, u64 bytes) {
    for (unsigned i = 0; i < PCI_STD_NUM_BARS; i++) {
        u64 base = pci_resource_start(gpu, i), size = pci_resource_len(gpu, i);
        if ((pci_resource_flags(gpu, i) & IORESOURCE_MEM) && pa >= base &&
            pa - base <= size && bytes <= size - (pa - base))
            return true;
    }
    return false;
}
int m3_native_channel_acquire(struct mos_native_aliases *aliases, u64 *lease) {
    return m3_native_channel_acquire_on(0, aliases, lease);
}
int m3_native_channel_acquire_on(u32 index, struct mos_native_aliases *aliases, u64 *lease) {
    static bool reported;
    struct m3_owner_placement placement;
    if (!aliases || !lease || (index >= (native_context_ready ? native_context_count : m3_native_channel_count())))
        return -EINVAL;
    if (native_context_ready) {
        if (native_channel_held[index] || next_native_lease == ~0ULL ||
            READ_ONCE(native_context_aliases[index].userd[0x8c / 4]) !=
                native_context_fenced_put[index])
            return -EBUSY;
        *aliases = native_context_aliases[index];
        native_channel_lease[index] = ++next_native_lease;
        native_channel_held[index] = true;
        *lease = native_channel_lease[index];
        return 0;
    }
    if (!generic_ready || native_channel_held[0] || generic_task_active) {
        if (!reported) {
            pr_warn("M3_NATIVE_BUSY ready=%u held=%u task=%u\n", generic_ready,
                    native_channel_held[0], generic_task_active);
            reported = true;
        }
        return -EBUSY;
    }
    int rc = m3_gpu_placement(&placement);
    if (rc)
        return rc;
    for (unsigned i = 0; i < ARRAY_SIZE(state_channels); i++)
        if (state_put[i] != state_fenced[i])
            return -EBUSY;
    unsigned channel;
    for (channel = 0; channel < ARRAY_SIZE(state_channels); channel++)
        if (state_channels[channel].old_handle == placement.channel)
            break;
    if (channel == ARRAY_SIZE(state_channels))
        return -EINVAL;
    const struct state_channel *q = &state_channels[channel];
    if (!q->entries || q->fifo_allocation >= ARRAY_SIZE(state_memory) ||
        q->userd_allocation >= ARRAY_SIZE(state_memory) ||
        q->fifo_offset > state_memory[q->fifo_allocation].bytes ||
        (u64)q->entries * 8 > state_memory[q->fifo_allocation].bytes - q->fifo_offset ||
        q->userd_offset > state_memory[q->userd_allocation].bytes ||
        0x90 > state_memory[q->userd_allocation].bytes - q->userd_offset)
        return -EINVAL;
    u32 __iomem *userd =
        (void __iomem *)((char __iomem *)state_memory[q->userd_allocation].cpu +
                         q->userd_offset);
    u32 get = readl((char __iomem *)userd + 0x88), put = readl((char __iomem *)userd + 0x8c);
    if (put >= q->entries || put != state_fenced[channel] % q->entries) {
        if (!reported) {
            pr_warn("M3_NATIVE_BUSY channel=%u get=%u put=%u owner_put=%u entries=%u\n",
                    q->old_handle, get, put, state_put[channel], q->entries);
            reported = true;
        }
        return -EBUSY;
    }
    u32 token = 0;
    for (unsigned i = 0; i < ARRAY_SIZE(state_resources); i++)
        if (state_resources[i].old_handle == q->old_handle)
            token = state_tokens[i];
    if (!token || !generic_context.doorbell || next_native_lease == ~0ULL)
        return -EINVAL;
    *aliases = (struct mos_native_aliases){
        .fifo = (void *)((char __iomem *)state_memory[q->fifo_allocation].cpu + q->fifo_offset),
        .entries = q->entries,
        .userd = (void *)userd,
        .userd_bytes = state_memory[q->userd_allocation].bytes - q->userd_offset,
        .doorbell = generic_context.doorbell,
        .doorbell_bytes = 65536,
        .token = token};
    native_channel_index = channel;
    native_channel_lease[0] = ++next_native_lease;
    native_channel_held[0] = true;
    *lease = native_channel_lease[0];
    return 0;
}
int m3_native_channel_release(u64 lease, u32 put) {
    u32 index = 0;
    while (index < NATIVE_CHANNELS &&
           !(native_channel_held[index] && lease == native_channel_lease[index]))
        index++;
    if (index == NATIVE_CHANNELS)
        return -ESTALE;
    if (native_context_ready) {
        if (put >= native_context_aliases[index].entries ||
            READ_ONCE(native_context_aliases[index].userd[0x8c / 4]) != put)
            return -EBUSY;
        native_context_fenced_put[index] = put;
        wmb();
        native_channel_returned(index);
        return 0;
    }
    const struct state_channel *q = &state_channels[native_channel_index];
    u32 __iomem *userd =
        (void __iomem *)((char __iomem *)state_memory[q->userd_allocation].cpu +
                         q->userd_offset);
    if (put >= q->entries || readl((char __iomem *)userd + 0x8c) != put)
        return -EBUSY;
    state_put[native_channel_index] = put;
    state_fenced[native_channel_index] = put;
    wmb();
    native_channel_returned(0);
    return 0;
}
static int start_object_owner(void) {
    struct m3_owner_placement placement;
    int rc = m3_gpu_placement(&placement);
    if (rc == -ENODEV) {
        pr_info("M3_OWNER_PLACEMENT absent=1 dynamic_vram=0\n");
        return 0;
    }
    if (rc)
        return rc;
    bool channel_found = native_context_ready;
    for (unsigned i = 0; i < ARRAY_SIZE(state_channels); i++)
        if (state_channels[i].old_handle == placement.channel)
            channel_found = true;
    if (!channel_found)
        return -EINVAL;
    /* Generic local/shared windows each consume 4 GiB of the actually owned
     * VA interval. Keep them outside every globally mapped model object. */
    u64 global_va = placement.va, global_bytes = placement.va_bytes;
    if (placement.va_bytes > (8ULL << 30)) {
        if ((global_va & ((1ULL << 32) - 1)) || global_bytes <= (8ULL << 30))
            return -EINVAL;
        global_va += 8ULL << 30;
        global_bytes -= 8ULL << 30;
    }
    u64 root;
    u32 tier;
    rc = m3_gpu_root(&root, &tier);
    if (!rc)
        rc = mos_role_memory_add_vram(placement.vram, placement.vram_bytes);
    if (!rc)
        rc = mos_role_gpu_init(root, tier, global_va, global_bytes);
    if (!rc) {
        struct m3_image_domain domain;
        int drc = m3_gpu_image_domain(&domain);
        if (!drc) {
            rc = mos_role_gpu_image_domain(root, tier, domain.va, domain.bytes,
                    domain.protected_va, domain.protected_bytes, placement.va, placement.va_bytes);
            if (!rc)
                pr_info("M3_IMAGE_DOMAIN active=1 root=%llx va=%llx bytes=%llu protected=%llx+%llu exact_leases=1\n",
                        root, domain.va, domain.bytes, domain.protected_va, domain.protected_bytes);
        } else if (drc != -ENODEV) rc = drc;
    }
    if (!rc)
        pr_info("M3_OWNER_PLACEMENT active=1 vram=%llx bytes=%llu va=%llx va_bytes=%llu "
                "channel=%llx\n",
                placement.vram, placement.vram_bytes, placement.va, placement.va_bytes,
                placement.channel);
    return rc;
}
/* Import only the paired producer's idle channel; no historical model Image
 * table, captured setup launch or guessed VA pool participates in this path.
 * The same object allocator/PTE writer and native post/poll are used below. */
static int native_channel_aliases(struct pci_dev *gpu, const struct m3_native_context *n,
                                  struct mos_native_aliases *out) {
    if (n->version != M3_NATIVE_CONTEXT_VERSION || (n->compute_class != 0xcec0 && n->compute_class != 0) ||
        n->copy_class != 0xcab5 || !n->copy_handle || n->copy_handle == n->channel ||
        !n->token || n->token > 0xffffffffULL || n->arena_bytes != 65536 ||
        n->fifo_offset || n->fifo_entries != 1024 || n->userd_offset != 8192 ||
        !n->arena_va || n->arena_va > (1ULL << 40) - 65536 || n->arena_va & 4095 ||
        n->error_va != n->arena_va + n->arena_bytes || n->error_bytes != 4096 ||
        n->error_physical & 4095 || n->doorbell_physical & 4095 ||
        n->doorbell_bytes != 65536)
        return -EINVAL;
    for (unsigned i = 0; i < ARRAY_SIZE(n->arena_pages); i++) {
        if ((n->arena_pages[i] & 4095) || !mos_role_memory_contains(n->arena_pages[i], 4096))
            return -EINVAL;
        for (unsigned j = 0; j < i; j++)
            if (n->arena_pages[i] == n->arena_pages[j])
                return -EINVAL;
        if (n->arena_pages[i] == n->error_physical)
            return -EINVAL;
    }
    /* The CPU FIFO alias spans the first two pages; other pages need not be
     * contiguous. The imported producer reservation remains live throughout. */
    if (n->arena_pages[1] != n->arena_pages[0] + 4096 ||
        !mos_role_memory_contains(n->error_physical, 4096) ||
        !m3_bar_range(gpu, n->doorbell_physical, n->doorbell_bytes))
        return -EINVAL;
    struct mos_native_aliases aliases = {
        .fifo = __va(n->arena_pages[0]), .entries = n->fifo_entries,
        .userd = __va(n->arena_pages[n->userd_offset / 4096]), .userd_bytes = 4096,
        .doorbell = ioremap(n->doorbell_physical, n->doorbell_bytes),
        .doorbell_bytes = n->doorbell_bytes, .token = n->token};
    if (!aliases.doorbell)
        return -ENOMEM;
    if (READ_ONCE(aliases.userd[0x8c / 4]) != 0)
        return -EBUSY;
    *out = aliases;
    return 0;
}
/* The first channel owns the producer placement; a second one shares its
 * client, VAS and doorbell aperture with its own queue, error page and token. */
static int native_context_start(struct pci_dev *gpu, const struct m3_native_context *n,
                                u32 count) {
    if (native_context_ready || m3_native_channel_in_use() || !count || count > NATIVE_CHANNELS)
        return -EINVAL;
    struct mos_native_aliases aliases[NATIVE_CHANNELS];
    for (u32 i = 0; i < count; i++) {
        if (i && (n[i].client != n[0].client || n[i].vas != n[0].vas ||
                  n[i].channel == n[0].channel || n[i].token == n[0].token ||
                  n[i].doorbell_physical != n[0].doorbell_physical))
            return -EINVAL;
        for (u32 j = 0; j < i; j++) {
            if(n[i].channel==n[j].channel || n[i].token==n[j].token ||
               n[i].error_physical==n[j].error_physical)return -EINVAL;
            for (unsigned p = 0; p < ARRAY_SIZE(n[i].arena_pages); p++)
                for (unsigned q = 0; q < ARRAY_SIZE(n[j].arena_pages); q++)
                    if (n[i].arena_pages[p] == n[j].arena_pages[q] ||
                        n[i].arena_pages[p] == n[j].error_physical ||
                        n[i].error_physical == n[j].arena_pages[q])
                        return -EINVAL;
        }
        int rc = native_channel_aliases(gpu, n + i, aliases + i);
        if (rc)
            return rc;
    }
    struct m3_owner_placement placement;
    int rc = m3_gpu_placement(&placement);
    if (rc || placement.channel != n[0].channel)
        return rc ? rc : -EINVAL;
    for (u32 i = 0; i < count; i++) {
        native_context_aliases[i] = aliases[i];
        native_context_fenced_put[i] = 0;
    }
    native_context_count = count;
    native_context_ready = true;
    rc = start_object_owner();
    if (rc) {
        native_context_ready = false;
        return rc;
    }
    for (u32 i = 0; i < count; i++)
        pr_info("M3_NATIVE_CONTEXT_INHERIT channel=%llx compute=%llx copy=%llx put=0 "
                "captured_model_work=0 index=%u of=%u\n", n[i].channel, n[i].compute_class,
                n[i].copy_class, i, count);
    return 0;
}
int m3_generic_start(struct pci_dev *gpu) {
    struct l1_context c = {0};
    void *source;
    u64 start = role_now_ns(), stage = start, end;
    int rc = role_gpu_image_wait();
    if (rc)
        return rc;
    /* Both native and captured owners use this device clock. The native
     * context path returns below, so mapping it only in captured restore
     * left every native Step with gpu_start=0 and invalid device intervals. */
    u64 timer = pci_resource_start(gpu, 0) + 0xbb0000;
    if (!m3_bar_range(gpu, timer, 4096))
        return -EINVAL;
    state_profile.timer = ioremap(timer, 4096);
    if (!state_profile.timer)
        return -ENOMEM;
    struct m3_native_context native[NATIVE_CHANNELS];
    rc = m3_gpu_native_contexts(native, NATIVE_CHANNELS);
    if (rc > 0)
        return native_context_start(gpu, native, rc);
    if (rc != -ENODEV)
        return rc ? rc : -EINVAL;
    end = role_now_ns();
    pr_info("ROLE_RESTORE phase=image_wait elapsed_ns=%llu\n", end-stage);
    stage = end;
    static_assert(ARRAY_SIZE(m3_aliases) == ARRAY_SIZE(state_memory));
    static_assert(ARRAY_SIZE(m3_tokens) == ARRAY_SIZE(state_tokens));
    for (unsigned i = 0; i < ARRAY_SIZE(state_memory); i++) {
        const struct m3_alias *a = &m3_aliases[i];
        if (a->bytes == 0 || a->bytes > 32ULL << 30)
            return -EINVAL;
        state_memory[i].bytes = a->bytes;
        if (a->cls == 0x40) {
            if (!m3_bar_range(gpu, a->physical, a->bytes))
                return -EINVAL;
            state_memory[i].cpu = ioremap_wc(a->physical, a->bytes);
        } else if (a->cls == 0x3e) {
            bool low = a->physical >= M3_LOW_BASE &&
                       a->physical - M3_LOW_BASE <= M3_LOW_SIZE &&
                       a->bytes <= M3_LOW_SIZE - (a->physical - M3_LOW_BASE);
            bool high = a->physical >= M3_HIGH_BASE &&
                        a->physical - M3_HIGH_BASE <= M3_HIGH_SIZE &&
                        a->bytes <= M3_HIGH_SIZE - (a->physical - M3_HIGH_BASE);
            if (!low && !high)
                return -EINVAL;
            state_memory[i].cpu = __va(a->physical);
        } else
            return -EINVAL;
        if (!state_memory[i].cpu)
            return -ENOMEM;
    }
    memcpy(state_tokens, m3_tokens, sizeof(state_tokens));
    u64 doorbell = m3_doorbell;
    if (!m3_bar_range(gpu, doorbell, 65536))
        return -EINVAL;
    c.doorbell = ioremap(doorbell, 65536);
    if (!c.doorbell)
        return -ENOMEM;
    source = memremap(0x100000000ULL, STATE_IMAGE_BYTES, MEMREMAP_WB);
    if (!source)
        return -ENOMEM;
    pr_info("M3_GENERIC_BEGIN allocations=%zu channels=%zu rm_linked=0 token_gate=0\n",
            ARRAY_SIZE(state_memory), ARRAY_SIZE(state_channels));
    /* Queue memory belongs to the freshly initialized bring-up channels, not
     * the application snapshot. The latter contains old GPPut publications
     * even for channels not used by setup. Never publish those stale entries.
     * The typed bring-up ends before application submission on these newly
     * allocated channels. Require their unpublished producer cursor, then
     * track real work-completion fences from that initial state. USERD+0x88
     * is not a qualified GPGet writeback on this Blackwell channel.
     */
    for (unsigned i = 0; i < ARRAY_SIZE(state_channels); i++) {
        const struct state_channel *q = &state_channels[i];
        if (!q->entries || q->userd_allocation >= ARRAY_SIZE(state_memory) ||
            q->userd_offset > state_memory[q->userd_allocation].bytes ||
            0x90 > state_memory[q->userd_allocation].bytes - q->userd_offset)
            return -EINVAL;
        const char __iomem *userd =
            (const char __iomem *)state_memory[q->userd_allocation].cpu + q->userd_offset;
        u32 put = readl(userd + 0x8c);
        if (put != 0) {
            pr_err("M3_CHANNEL_ALREADY_PUBLISHED channel=%u put=%u\n", q->old_handle, put);
            return -EBUSY;
        }
        state_put[i] = put;
        state_fenced[i] = put;
    }
    pr_info("M3_CHANNEL_INHERIT channels=%zu empty=1 snapshot_queues=0\n",
            ARRAY_SIZE(state_channels));
    end = role_now_ns();
    pr_info("ROLE_RESTORE phase=aliases elapsed_ns=%llu\n", end-stage);
    stage = end;
    bool register_setup = state_setup_register_only(source);
    if (!register_setup) {
        rc = state_copy_snapshot(source, true);
        if (rc)
            return rc;
    }
    pr_info("ROLE_RESTORE_SETUP register_only=%u initial_snapshot_deferred=%u\n",
            register_setup, register_setup);
    end = role_now_ns();
    pr_info("ROLE_RESTORE phase=payload_restore elapsed_ns=%llu\n", end-stage);
    stage = end;
    rc = generic_attach(&c, source);
    if (rc)
        return rc;
    end = role_now_ns();
    pr_info("ROLE_RESTORE phase=engine_attach elapsed_ns=%llu total_ns=%llu\n", end-stage, end-start);
    rc = start_object_owner();
    if (rc)
        return rc;
    pr_info("M3_GENERIC_SERVICE_READY rm_linked=0 boot_request_fixture=0\n");
    return 0;
}
