/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_EXPERT_SET_H
#define MODELOS_EXPERT_SET_H
#include "expert-input.h"
#include "../platform/objects.h"
struct mos_expert_layer {
 const struct mos_strata_expert_format *format;
 const struct mos_source_object *tensors[3];
 mos_u32 experts;
};
enum mos_expert_entry_state {MOS_EXPERT_ENTRY_EMPTY,MOS_EXPERT_ENTRY_PLANNED,MOS_EXPERT_ENTRY_REPLACING,MOS_EXPERT_ENTRY_OWNED,MOS_EXPERT_ENTRY_READY};
struct mos_expert_entry {
 struct mos_object_id object;
 void *ram;
 mos_u64 bytes,age;
 mos_u32 layer,expert,selected;
 enum mos_expert_entry_state state;
};
enum mos_expert_set_state {MOS_EXPERT_SET_IDLE,MOS_EXPERT_SET_LOADING,MOS_EXPERT_SET_READY,
 MOS_EXPERT_SET_FAILED,MOS_EXPERT_SET_QUARANTINED};
/* All metadata belongs to one Instance. The immutable layer descriptors and
 * entry storage outlive this binding. Capacity is admitted caller storage,
 * not a global model/worker count. Planned IDs occupy these same entries.
 * Entries keep real ObjectMemory Expert IDs; different Images/Instances never
 * share mutable cache state. No implicit eviction across a live GPU fence. */
struct mos_expert_set {
 const struct mos_expert_layer *layers;
 struct mos_expert_entry *entries;
 struct mos_expert_input input;
 mos_u64 loads,hits,source_bytes,allocated_bytes,clock,evictions;
 mos_u32 layer_count,capacity,slot,layer,count,cursor,active;
 enum mos_expert_set_state state;
 int borrowed,result;
};
int mos_expert_set_bind(struct mos_expert_set *,const struct mos_expert_layer *,mos_u32 layers,
 struct mos_expert_entry *,mos_u32 capacity,mos_u32 scratch_slot);
/* Owner snapshots the selected RAM expert IDs from the live route words.
 * Fully validates capacity before allocation. Empty selection is allowed.
 * Caller supplies the ready-word fence and retains its selected source view. */
int mos_expert_set_post(struct mos_expert_set *,mos_u32 layer,const int *,mos_u32 count);
int mos_expert_set_poll(struct mos_expert_set *);
/* Owner borrows the complete ready set before posting a CPU parent. get is
 * read-only and may run on its AP; put only after all CPU/GPU readers fenced.
 * GPU mapping leases independently prevent freeing their physical objects. */
int mos_expert_set_acquire(struct mos_expert_set *);
int mos_expert_set_get(const struct mos_expert_set *,mos_u32 layer,mos_u32 expert,
 const void **ram,mos_u64 *bytes,struct mos_object_id *object);
int mos_expert_set_put(struct mos_expert_set *);
/* At a caller-proven work fence: bounded one-object retirement per call.
 *0 pending,1 empty,<0 retained error. A failed free preserves its exact ID
 * for retry. Quarantined or borrowed sets cannot clear. Caller may drop the
 * binding/metadata only after1; otherwise every owning entry remains live. */
int mos_expert_set_clear(struct mos_expert_set *);
#endif
