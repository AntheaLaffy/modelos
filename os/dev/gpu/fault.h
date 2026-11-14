/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_GPU_FAULT_H
#define MODELOS_GPU_FAULT_H
#include "../../mem/mem.h"
struct mos_gpu_fault_ring {mos_mem_u64 physical;mos_mem_u32 entries,get;};
struct mos_gpu_fault {
 mos_mem_u64 address,instance,timestamp;mos_mem_u32 info,engine;
 mos_mem_u32 instance_aperture,address_aperture;
};
/* Separate optional producer record43/boot32; NativeContextv2 unchanged.
 * roots0 carries identity only, with no first-touch replay permission. */
struct mos_gpu_fault_binding {mos_mem_u64 version,channel,instance,bytes;mos_mem_u32 aperture,roots,owned,reserved;};
int mos_gpu_fault_binding_validate(const struct mos_gpu_fault_binding *);
/* Stable owner + coherent pinned entries*32B backing. 1 consumes one VALID
 * entry; caller then publishes ring.get to its actual hardware GET register.
 * 0 pending; negative preserves entry/output. No placement/replay fence. */
int mos_gpu_fault_take(struct mos_gpu_fault_ring *,mos_mem_u32 *words,
 mos_mem_u32 put,struct mos_gpu_fault *);
#endif
