/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_STRATA_INSTANCE_H
#define MODELOS_STRATA_INSTANCE_H
#include "../core/core.h"
#include "graph.h"
#include "expert-set.h"
#include "ple-input.h"
#include "sequence.h"
#include "../../os/mem/state/commit.h"
/* These are this Instance's admitted READY Tensor views. The caller owns all
 * mappings/programs/control templates and channel through the MODEL fence. */
struct mos_strata_live_io {
 int *tokens,*steps,*positions,*commit,*output,*ids,*gpu_slots;
 float *input,*cpu_output,*ple;
 volatile mos_u32 *seq,*flag,*a,*b;
 mos_u64 shape[9],slot_bytes,ple_bytes;mos_u32 max_tokens,top_k;
};
#define MOS_STRATA_ROUTE_LAYERS 64U
struct mos_strata_instance_binding {
 struct mos_strata_live_io io;
 struct mos_strata_dispatch_plan plan;
 const struct mos_strata_tier_image *image;
 struct mos_strata_residency *residency;mos_u64 residency_bytes;
 const struct mos_expert_layer *layers;
 struct mos_expert_entry *entries;mos_u32 entry_count,scratch_slot;
 int *selected;mos_u32 selected_capacity;
 const struct mos_source_object *ple_source;
 const unsigned char *ple_buffer;mos_u64 ple_buffer_physical;
 struct mos_strata_dispatch_ops ops;
};
/* A native FIFO tail is distinct from the forward MODEL release. For a
 * two-publication prefill, the first publication must release an actual
 * MODEL counter; its CPU commit finishes before the second publication. */
struct mos_strata_instance_step {
 const struct mos_strata_graph_submission *submissions;mos_u32 count;
 const struct mos_strata_graph_fence *fences;mos_u32 fence_count;
 /* Null for prompt chunks. Otherwise choose the accepted prefix from the
  * actual forward outputs before publishing the commit graph. Retained by
  * the Request through the final GPU and CPU fences. */
 struct mos_speculation *verify;
 /* Leading rows that carry the Step's tokens; the rest pad the Program at
  * later positions. Only these are routed to Experts, verified and
  * committed; the plan gives padding rows no Expert on either side. */
 mos_u32 rows;
};
enum mos_strata_instance_state {MOS_STRATA_INSTANCE_EMPTY,MOS_STRATA_INSTANCE_INIT_POST,
 MOS_STRATA_INSTANCE_INIT_POLL,MOS_STRATA_INSTANCE_READY,MOS_STRATA_INSTANCE_INPUT_POST,
 MOS_STRATA_INSTANCE_INPUT_POLL,MOS_STRATA_INSTANCE_GRAPH,MOS_STRATA_INSTANCE_DONE,
 MOS_INSTANCE_CACHE_RETIRE,MOS_STRATA_INSTANCE_CLOSE_POST,MOS_STRATA_INSTANCE_CLOSE_POLL,MOS_STRATA_INSTANCE_CLOSED,
 MOS_STRATA_INSTANCE_FAILED,MOS_STRATA_INSTANCE_QUARANTINED};
struct mos_strata_instance {
 struct mos_strata_instance_binding binding;
 struct mos_strata_instance_step step;
 struct mos_strata_tier_instance tier;
 struct mos_strata_dispatch *dispatch;
 struct mos_strata_graph graph;
 struct mos_expert_set experts;
 struct mos_ple_input ple;
 mos_u64 ticket,commit_ticket,position,route_clock;
 /* Routed row-Experts, those served from CPU memory, and the distinct CPU
  * Experts per layer, summed over Steps. */
 mos_u64 routed_rows,cpu_rows,cpu_experts;
 /* The same routed and CPU-served row-Experts per layer (first 64 layers). */
 mos_u64 layer_routed[MOS_STRATA_ROUTE_LAYERS],layer_cpu[MOS_STRATA_ROUTE_LAYERS];
 /* Per-layer CPU window handoff sums (window.h), over all Steps. */
 mos_u64 hop_in_ns,plan_ns,expert_ns,hop_out_ns,device_ns;
 /* Layers whose routed Experts were all GPU-resident and their CPU window
  * time (plan to CPU done); empty polls and the longest poll gap. */
 mos_u64 resident_layers,resident_ns,waits,gap_max;mos_u32 layer_cpu_rows;
 const int *tokens; /* Request-held immutable span through retirement. */
 struct mos_committed_version version;
 /* PLE output is scratch until the complete Step commits. */
 int ple_history[16],cpu_error,result;
 mos_u32 rows,kept,ple_cursor,commit_phase,leased;
 /* Slot window (rows of different slots, one token each): per-row positions, per-slot token history for the PLE
  * hashes, and the per-slot commit ports (16 ints each: keep, index, positions[8]) the cloned commit launches read. */
 const mos_u64 *row_positions;struct mos_committed_version *slot_versions;int *slot_ports;
 enum mos_strata_instance_state state;
};
/* Only owner progress posts; C++ production setup/staging runs on the existing
 * coordinator CPU Op, and its children use the supplied shared worker port.
 * Initial placement is CPU/disk; no captured expert cache is restored. */
int mos_strata_instance_open(struct mos_strata_instance *,const struct mos_strata_instance_binding *);
int mos_strata_instance_start(struct mos_strata_instance *,const struct mos_strata_instance_step *,
 const int *,mos_u32 rows,mos_u64 position);
/* A window whose row s is slot s's next token at positions[s] (no drafts, no verification: every row is kept).
 * slot_versions: committed per-bank records, published only after the whole Step fence; ports: 16 ints per slot. */
int mos_strata_instance_start_slots(struct mos_strata_instance *,const struct mos_strata_instance_step *,
 const int *tokens,mos_u32 rows,const mos_u64 *positions,struct mos_committed_version *slot_versions,int *ports);
/*0 pending,1 READY/DONE/CLOSED,negative failure. Unknown CPU/GPU ownership
 * quarantines the entire caller-owned context. No synthetic GPU flags. */
int mos_strata_instance_poll(struct mos_strata_instance *);
int mos_strata_instance_retire_step(struct mos_strata_instance *);
int mos_strata_instance_close(struct mos_strata_instance *);
#endif
