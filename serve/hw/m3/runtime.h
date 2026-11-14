/* SPDX-License-Identifier: GPL-2.0-only */
#ifndef MODELOS_M3_RUNTIME_H
#define MODELOS_M3_RUNTIME_H
#include <linux/types.h>
#include "placement.h"
#include "native-context.h"
#include "../../../os/dev/gpu/fault.h"
int m3_gpu_native_context(struct m3_native_context *context);
/* Every recorded idle native channel (the first owns the placement); count or -ENODEV. */
int m3_gpu_native_contexts(struct m3_native_context *contexts, u32 capacity);
/* The GPU's compute units (SMs) as its GSP reported them during bring-up. */
int m3_gpu_compute_units(u32 *units);
/* RM's PMU clock samples since the previous call: count, GPC, active GPC and
 * DRAM kHz (min, mean, max each), span in us, other GSP frames read. */
int m3_gpu_clock_samples(u32 out[12]);
/* Single owner, after bring-up. Tier0=reserved SYS RAM,Tier1=physical VRAM.
 * Fence the device's work before altering mappings; these calls do not stop it.
 * No allocator, RM symbol, task, sleep or lock is used by the runtime calls. */
int m3_gpu_read_u64(u64 address, u32 tier, u64 *value);
int m3_gpu_write_u64(u64 address, u32 tier, u64 value);
/* Bounded contiguous table transfer; selector restored before return. */
int m3_gpu_read_words(u64 address, u32 tier, u64 *values, u32 count);
int m3_gpu_write_words(u64 address, u32 tier, const u64 *values, u32 count);
int m3_gpu_flush(void);
int m3_gpu_root(u64 *root, u32 *tier);
/* Read-only mapping-failure evidence from the same canonical VA walker. */
void m3_gpu_map_error(u64 va,u64 physical,u64 bytes,u32 tier,int status);
/* Read-only owner fault evidence: VA low/high, instance low/high, info.
 * Same BAR registers used by boot fault_walk; does not acknowledge/reset. */
int m3_gpu_fault_snapshot(u32 words[5]);
/* C369 replayable fault ring in owner-held coherent SYS backing. Bind only
 * with the channel quiescent; retain backing until disabled after its work
 * fences. Poll consumes one actual valid entry (1), or returns pending (0).
 * Ring size is derived from bytes; entries are the hardware's32-byte ABI. */
int m3_gpu_fault_buffer_bind(struct mos_gpu_fault_ring *,u64 physical,u64 bytes);
int m3_gpu_fault_buffer_poll(struct mos_gpu_fault_ring *,struct mos_gpu_fault *);
int m3_gpu_fault_buffer_disable(struct mos_gpu_fault_ring *);
/* Exact original channel instance binding; absent optional handoff=-ENOENT. */
int m3_gpu_fault_context(u64 channel,struct mos_gpu_fault_binding *);
/* Same MMU completion sequence as invalidate, with replay START_ACK_ALL.
 * Caller first completes and publishes its Move/mapping fence. */
int m3_gpu_replay_post(u64 root,u32 tier,u64 *fence);

/* Boot operation31: derived from paired successful private VAS+PDB RPCs. */
struct m3_image_domain {
    u64 version, client, vas, root, tier, va, bytes, protected_va, protected_bytes;
};
int m3_gpu_image_domain(struct m3_image_domain *domain);
int m3_gpu_placement(struct m3_owner_placement *placement);
int m3_gpu_invalidate_post(u64 root, u32 tier, u64 *fence);
int m3_gpu_invalidate_poll(u64 fence); /* 0 pending,1 complete,<0 error */
int m3_gpu_translate(u64 root, u32 tier, u64 va, u64 *physical, u32 *target_tier);
/* Caller supplies an RM/GMC payload, not an outer MCTP frame. RM sequence is
 * assigned from the live queue. Poll returns every frame,including events;
 * the owner correlates replies and must not discard firmware notifications. */
int m3_gsp_post(u32 type, const u8 *payload, u32 bytes, u32 *sequence);
int m3_gsp_poll(u32 *type, u8 *payload, u32 capacity, u32 *bytes);
#endif
