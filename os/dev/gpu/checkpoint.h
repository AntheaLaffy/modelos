/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_FLASH_CHECKPOINT_COPY_H
#define MODELOS_FLASH_CHECKPOINT_COPY_H
/* Include after the platform's u8/u32/u64/size_t and errno definitions. */
#include "../../mem/state/checkpoint.h"
#include "../../../serve/gpu-native/native.h"

enum mos_checkpoint_direction {MOS_CHECKPOINT_SAVE,MOS_CHECKPOINT_RESTORE};
enum mos_checkpoint_copy_phase {MOS_CHECKPOINT_COPY_EMPTY,MOS_CHECKPOINT_COPY_POST,
 MOS_CHECKPOINT_COPY_POLL,MOS_CHECKPOINT_COPY_DONE,MOS_CHECKPOINT_COPY_UNKNOWN};
struct mos_checkpoint_copy_io {
 struct mos_native_dma *copies;size_t copy_capacity;
 mos_mem_u32 *commands;size_t command_capacity;
 mos_mem_u64 push,release;mos_mem_u32 *release_cpu,value;
};
struct mos_checkpoint_copy {
 struct mos_native_channel *channel;
 struct mos_checkpoint_copy_io io;
 mos_mem_u64 ticket,payload_bytes,transfer_bytes,completed_bytes;
 mos_mem_u32 copies,words,phase,cancel;int error;
};
/* Zero-initialized owner storage; start returns0 for posted OR pending.
 * regions is the admitted running-state plan (packed offsets). snapshot is
 * an owner-held mapped GPU VA, which may back RAM or VRAM. Disk must first
 * restore a bounded mapped payload; CE never addresses disk directly.
 * Every chunk is <=1GiB; a restore also copies DEAD to its pooled mirror.
 * One final real SYS release fences the complete scatter batch.
 *
 * Caller excludes physical aliases and owns the actual Image/storage-owner
 * generation, bank/exclusive writer lease, source/destination Objects,
 * mappings, channel lease, descriptors, command and release storage until
 * exact retirement. This helper neither acquires nor returns those leases.
 * Input plan/io may retire after successful preparation; persistent copies
 * and command/release buffers must remain immutable. Validation failure
 * leaves job unchanged; encoding failure may modify staging, never posts it.
 * No token/KV provenance, snapshot publication or cache hit is implied.
 */
int mos_checkpoint_copy_start(struct mos_checkpoint_copy *,
 struct mos_native_channel *,const struct mos_checkpoint_region *,mos_mem_u32 count,
 mos_mem_u64 snapshot,mos_mem_u64 snapshot_bytes,enum mos_checkpoint_direction,
 const struct mos_checkpoint_copy_io *);
/*0pending,1complete,negative failure. A negative result with phase POLL or
 * UNKNOWN still owns all operands. Poll errors retain the exact ticket and
 * may be drained by later polls; they never turn into successful snapshots.
 * UNKNOWN requires actual device recovery. There is no timeout reclamation.
 */
int mos_checkpoint_copy_poll(struct mos_checkpoint_copy *);
/* Cancel drains the current batch before returning -ECANCELED; no partly
 * restored bank is publishable. An unposted busy-channel batch can retire
 * without publication. Owner progress stays pollable; no indefinite HLT. */
void mos_checkpoint_copy_cancel(struct mos_checkpoint_copy *);
#endif
