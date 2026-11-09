/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_DATA_INPUT_H
#define MODELOS_DATA_INPUT_H
#include "moves.h"
enum mos_data_source_kind {MOS_DATA_ZERO,MOS_DATA_RAW,MOS_DATA_PACK};
/* Exact initialized intervals in one caller-owned Tensor backing. Gaps remain
 * untouched: neither padding nor unobserved driver state is invented here.
 * PACK positions are logical offsets in the already admitted source1 view. */
struct mos_data_span {mos_u64 offset,bytes,source;mos_u32 kind,reserved;};
enum mos_data_phase {MOS_DATA_EMPTY,MOS_DATA_NEXT,MOS_DATA_RESERVE,
 MOS_DATA_MOVE_POST,MOS_DATA_MOVE_POLL,MOS_DATA_CPU_POST,
 MOS_DATA_CPU_POLL,MOS_DATA_READY,MOS_DATA_FAILED,MOS_DATA_UNCERTAIN};
struct mos_data_input {
 const struct mos_data_span *spans;const unsigned char *raw;
 unsigned char *destination;const void *copy_source;void *copy_destination;
 mos_u64 position,copy_bytes,initialized_bytes,cpu_ops,move_ops,ticket;
 mos_u32 count,span,slot,scratch,zero;enum mos_data_phase phase;int error;
};
/* Keep descriptor/raw bytes and destination pinned through completion or a
 * fenced failure. Source1 must stay bound to its admitted catalog throughout.
 * This initializes bytes only; allocation, VA leases and visibility to GPU
 * readers belong to the owning Instance after the final CPU fence. */
int mos_data_input_start(struct mos_data_input *,const struct mos_data_span *,mos_u32,
 void *destination,mos_u64 bytes,const void *raw,mos_u64 raw_bytes,
 mos_u64 pack_logical_bytes,mos_u32 scratch_slot);
/* A PACK span is one Move directly into its Model Object, filled by the
 * transport's queue geometry. RAW/ZERO spans are CPU Ops. No extra scratch
 * allocation or post-DMA CPU copy.0 pending,1 all intervals fenced. */
int mos_data_input_poll(struct mos_data_input *);
/* Unknown publication retains context, operands and scratch for recovery. */
int mos_data_input_retire(struct mos_data_input *);
#endif
