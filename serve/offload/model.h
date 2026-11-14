/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_STRATA_MODEL_H
#define MODELOS_STRATA_MODEL_H
#include "data-image.h"
#include "../../os/image/graphs.h"
#include "../../os/image/image.h"
#include "../../os/image/checkpoint.h"
#include "../../os/mem/mapped.h"
#include "../../os/mem/prefix/snapshot.h"
struct mos_text_model;
/* Image activation is an owner-driven sequence of disk/CPU/MMU Ops.
 * The raw-directory view is exposed first (data=NULL), before opening the
 * Expert source. Load Programs then continue polling to READY and bind the
 * provider. Retire the provider before retiring this activation. */
int mos_strata_image_post(void **activation);
int mos_strata_image_poll(void *activation);
int mos_strata_image_view(void *activation,struct mos_data_image **data,
                          const void **raw,mos_u64 *raw_bytes);
int mos_strata_image_retire(void *activation);
int mos_strata_image_memory(void *activation,mos_u64 output[2]);
/* Create/prepare_poll load Programs before binding the expert source disk.
 * Bind then borrows a READY data activation and its raw source through close. The returned owner retains its own programs,
 * controls, CPU state, text and frame, including a failed/uncertain open.
 * Every successful poll joins MODEL/native/CPU fences and returns the exclusive
 * device channel. Owner serializes all calls; there is no model singleton. */
struct mos_image_owner_binding {
 struct mos_program_source source;struct mos_data_source controls;
 mos_u64 owner_bytes,banks_offset,maps_offset,control_banks_offset,control_maps_offset;
 struct mos_image_graph_workspace graphs;
};
int mos_image_owner_layout(const void *,mos_u64,mos_u64,mos_u32,mos_u32,
    const struct mos_image_graph_abi *,struct mos_image_owner_binding *);
int mos_strata_model_create(void **model,const void *raw,mos_u64 bytes);
int mos_strata_model_describe(void *model,struct mos_model_description *description);
int mos_image_directory_describe(const void *,mos_u64,mos_u64,mos_u32,struct mos_model_description *);
int mos_strata_model_prepare_poll(void *model);
int mos_strata_model_bind(void *model,struct mos_data_image *,const void *,mos_u64);
int mos_strata_model_bind_poll(void *model);
/* Select the slot (0..3) whose session state the next state restore, prompt and windows use; between requests,
 * with nothing in flight. Slot 0 is the Image's own session. */
int mos_strata_model_slot(void *model,mos_u32 slot);
/* Restore the immutable initialized state version. Snapshot storage and all
 * commands remain owned through poll; no idle reset or whole-KV clear. */
int mos_strata_model_state_post(void *model);
int mos_strata_model_state_poll(void *model);
/* Provider-owned mapped payload and charged private copy/map/Region staging.
 * copy.image/channel/layout/version are bound by this model, not the caller.
 * SAVE freezes the current bank Commit; RESTORE borrows target.version.
 * Hold this descriptor, source version, payload/mappings and staging through
 * state_poll==1 or recovery. Only then is SAVE version publishable.
 * Currently admits the exclusive session bank, not slot-window banks.
 */
struct mos_strata_checkpoint {
 struct mos_committed_version version;
 struct mos_checkpoint_state_input copy;
};
/* Between Steps, copy the actual Commit and its charged workspace/payload
 * requirements into disjoint outputs. Version zero has no reusable prefix.
 * Neither a query nor its map-independent sizes publish a snapshot. */
int mos_strata_model_checkpoint_describe(void *model,struct mos_committed_version *,
 struct mos_checkpoint_schema_workspace *);
int mos_strata_model_checkpoint_post(void *model,struct mos_strata_checkpoint *);
/* One provider-owned committed snapshot. Metadata and payload live in one
 * charged mapped RAM Object. This descriptor, model, source bank and request
 * remain held throughout post/poll; only poll==1 permits radix publication.
 * No index, key allocation, transport or cache policy is duplicated here. */
struct mos_strata_snapshot {
 struct mos_strata_checkpoint checkpoint;
 struct mos_checkpoint_frame_layout frame;
 struct mos_mapped_ram backing;
 mos_u64 schema_bytes;mos_u32 phase;int error;
};
int mos_strata_snapshot_post(void *model,struct mos_strata_snapshot *);
int mos_strata_snapshot_poll(void *model,struct mos_strata_snapshot *);
/* Existing snapshot version/payload stay immutable through complete restore.
 * Only a restored poll==1 can be reported as a prefix hit. */
int mos_strata_snapshot_restore(void *model,struct mos_strata_snapshot *);
int mos_strata_snapshot_retire(void *model,struct mos_strata_snapshot *);
int mos_strata_model_prefix_budget(void *model,mos_u64 *);
int mos_strata_model_prefix_open(void *model,const struct mos_object_id *logical_owner,void **owner);
int mos_strata_model_prefix_rebind(void *model,const struct mos_object_id *logical_owner,void *owner);

struct mos_speculation;
mos_u32 mos_strata_model_capacity(void *model);
/* Post copies the input rows and pins the optional verification descriptor
 * through poll. The window Program with the fewest rows holding them runs;
 * extra Program rows repeat the last input at the next positions and are
 * never committed. Returned output is a model-owned view of the committed
 * rows, valid until the next window post/reset/retirement. */
int mos_strata_model_post(void *model,mos_u32 phase,const int *tokens,mos_u32 rows,mos_u32 position,
 struct mos_speculation *verify);
int mos_strata_model_poll(void *model,const int **output,mos_u32 *rows);
/* A window of `rows` slots, row s = slot s's next token at positions[s]: the g4x1 Program (-ENOSYS in an Image
 * without it). No drafts, no verification: every row is kept and its output is that slot's next token. The slot
 * sessions live at their own addresses (all mapped); poll as for a normal window. */
int mos_strata_model_post_slots(void *model,const int *tokens,mos_u32 rows,const mos_u64 *positions);
int mos_strata_model_slot_park(void *model,mos_u32 slot);
int mos_strata_model_slot_move(void *model,mos_u32 to);
int mos_strata_model_prompt_multi(void *model,const int *tokens,const mos_u32 *counts,const mos_u32 *banks,mos_u32 n);
/* Strata's batched prompt path: `count` prompt tokens at positions from
 * `position`, read in chunks (serve/offload/prefill.c), blocking until done.
 * tokens[count] must be readable too (the draft head's last prompt cell takes it).
 * -ENOSYS in an Image without the prompt modules. The next Step runs at
 * position+count. */
int mos_strata_model_prompt(void *model,const int *tokens,mos_u32 count,mos_u32 position);
/* Draft head (Strata MtpDrafter). drafts: chain length per round, 0 when the
 * Image has no draft-head Programs. kind 0 runs the prompt pass over cells
 * [position, position+rows) with tokens[t] the token at position+t+1; kind 1
 * runs one round after a window at position, with tokens that window's
 * committed outputs and rows their count. Poll returns a model-owned view of
 * the drafts (kind 1), valid until the next draft post/reset/retirement. */
mos_u32 mos_strata_model_drafts(void *model);
/* Since bind, summed over windows: routed row-Experts, those served from CPU
 * memory, distinct CPU Experts per layer; then the per-layer handoff in ns:
 * routing seen to CPU start, CPU start to GPU plan, plan to CPU done, CPU
 * done to finished flag, flag to the next routing seen; layers with every
 * routed Expert GPU-resident and their CPU window ns; empty routing polls
 * and the longest gap between two polls (a maximum, not a sum). */
int mos_strata_model_windows(void *model,mos_u64 out[12]);
int mos_strata_model_draft_post(void *model,mos_u32 kind,const int *tokens,mos_u32 rows,mos_u32 position);
int mos_strata_model_draft_poll(void *model,const int **drafts,mos_u32 *count);
/* Poll starts retirement at READY with no live Requests/Steps. Caller keeps
 * the handle through0/error;1 frees it. The compatibility close waits here. */
int mos_strata_model_close_poll(void *model);
int mos_strata_model_close(void *model);
/* output has MOS_PROFILE_WORDS entries, using platform/profile.h. */
int mos_strata_model_profile(void *model,mos_u32 op,mos_u64 *output);
/* memory/policy.h choice; only between fenced model/Move windows. */
int mos_strata_model_policy(void *model,mos_u32 kind);
/* The Instance's policy as the results line records it: its name and its
 * knobs (legacy eight output fields; optional ninth is resident-prefix). */
const char *mos_strata_model_policy_name(void *model);
int mos_strata_model_policy_get(void *model,mos_u64 *out,u32 count);
int mos_strata_model_policy_knob(void *model,mos_u32 knob,mos_u64 value);
/* Routed and CPU-served row-Experts per layer since open; returns layers written.
 * moves: Expert tier promotions, bytes RAM->VRAM, displaced bytes VRAM->RAM. */
int mos_strata_model_layer_routes(void *model,mos_u64 *routed,mos_u64 *cpu,mos_u32 n,mos_u64 *moves);
int mos_strata_model_memory(void *model,mos_u64 output[3]);
struct mos_text_model *mos_strata_model_text(void *model);
/* Bytes for the next Expert RAM bank: never more than what the layout still
 * needs, and never more than one granule-aligned region of what is free.
 * The align is DOWN on purpose — rounding a non-multiple remainder up asks
 * for more than `remaining`, and the unsigned subtract then wraps, which
 * makes every later bank request the whole free pool. */
static inline mos_u64 mos_strata_expert_bank_bytes(mos_u64 remaining,mos_u64 largest,mos_u64 granule)
{mos_u64 need=(remaining/granule)*granule;return need<largest?need:largest;}
#endif
