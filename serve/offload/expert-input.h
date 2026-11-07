/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_EXPERT_INPUT_H
#define MODELOS_EXPERT_INPUT_H
#include "catalog.h"
/* Instance-owned restoration of one routed expert's typed gate/up/down data.
 * Caller pins the destination Expert object and keeps the selected immutable
 * source bound through all polls. Only the owner touches this state; the CPU
 * continuation borrows copy operands after its disk fence. No allocation or
 * alternate reader/queue here. One scratch slot of the shared Move port.
 * Destination is unreadable until poll returns1; it remains caller-owned. */
enum mos_expert_input_state {
 MOS_EXPERT_EMPTY,MOS_EXPERT_RESERVE,MOS_EXPERT_POST,MOS_EXPERT_POLL,
 MOS_EXPERT_RELEASE,MOS_EXPERT_READY,MOS_EXPERT_FAILED,MOS_EXPERT_QUARANTINED
};
struct mos_expert_input {
 struct mos_source_expert_part parts[3];
 void *destination;
 const void *source;
 void *copy_destination;
 mos_u64 copy_bytes,copied_bytes;
 mos_u32 slot,part;
 enum mos_expert_input_state state;
 int result,scratch;
};
int mos_expert_input_start(struct mos_expert_input *,const struct mos_source_object *const tensors[3],
 const struct mos_strata_expert_format *,mos_u32 expert,mos_u32 scratch_slot,void *destination,mos_u64 bytes);
/* Bounded progress:0 pending,1 complete,negative fenced failure or-117 unknown
 * ownership. Busy scratch/port is retried. A failed release never repolls an
 * already completed Op. Call only on the serialized owner, not a CPU worker. */
int mos_expert_input_poll(struct mos_expert_input *);
/* Ends this context's operand borrow after READY/FAILED. Caller separately
 * fences every later CPU/GPU reader before freeing the destination object.
 * An unknown fence/reservation cannot retire; preserve context and operands. */
int mos_expert_input_retire(struct mos_expert_input *);
#endif
