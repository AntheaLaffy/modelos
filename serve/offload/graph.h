/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_STRATA_GRAPH_H
#define MODELOS_STRATA_GRAPH_H
#include "window.h"
struct mos_native_channel;
/* Actual Image-owned opaque pushbuffer and tail SYS release. Its provider
 * holds the channel lease, every QMD/program/mapping and release backing.
 * Setup submissions contain no model work. CPU windows begin before the
 * first work publication; no captured activations or routes are injected. */
struct mos_strata_graph_submission {
 struct mos_native_channel *channel;
 mos_u64 push;
 mos_u32 words,*release,value,work;
};
/* Independently observed MODEL graph releases, distinct from per-publication
 * queue fences. Native post resets its release word; it must never overwrite
 * these model-owned counters. Provider resets them only after a prior fence. */
struct mos_strata_graph_fence {
 const volatile void *cpu;
 mos_u64 value;
 mos_u32 width;
};
struct mos_strata_graph_binding {
 const struct mos_strata_graph_submission *submissions;
 mos_u32 count;
 const struct mos_strata_graph_fence *fences;
 mos_u32 fence_count;
 struct mos_strata_window_binding cpu;
};
enum mos_strata_graph_state {MOS_GRAPH_IDLE,MOS_GRAPH_POST,MOS_GRAPH_POLL,
 MOS_GRAPH_COMPLETE,MOS_GRAPH_FAILED,MOS_GRAPH_QUARANTINED};
/* Caller-owned Instance state, never a task/thread or another device queue. */
struct mos_strata_graph {
 struct mos_strata_graph_binding binding;
 struct mos_strata_window window;
 mos_u64 ticket;
 mos_u32 cursor,window_live,cpu_complete,fence_cursor;
 enum mos_strata_graph_state state;
 int result,cpu_error,gpu_error;
};
/* Producer-sorted immutable actual descriptors. Provider acquires a real
 * GPU VA lease for count512-byte slots, retains every other Image binding,
 * and publishes these staging bytes only after successful preparation.
 * Only enabled dependent pointers and framed PCAS/inline-QMD references move;
 * programs, constants, counters and opaque data parameters are preserved.
 * Source/output intervals must be valid and disjoint. Invalid input leaves
 * output untouched. This is preparation, never ownership or launch proof. */
struct mos_strata_qmd_source {mos_u64 address;mos_u32 words[96];};
int mos_strata_graph_qmds(const struct mos_strata_qmd_source *,mos_u32,
 mos_u64,void *,mos_u64);
int mos_strata_graph_push(const struct mos_strata_qmd_source *,mos_u32,
 mos_u64,const void *,mos_u32,void *,mos_u64);
/* After graph_push, bind the explicit final compute four-word native tail.
 * Source/target16-byte intervals are real admitted mappings; retain the entire
 * target (timestamp included) through the GPU fence. Payload/flags and every
 * earlier word, including inline QMD/model releases, stay byte-identical.
 * Preserve source FLUSH_DISABLE. A native tail is NOT a model-work fence:
 * retain the channel and every operand until graph_poll joins MODEL+CPU.
 * Invalid input leaves output untouched; no ownership or launch is implied. */
int mos_strata_graph_tail(const void *,mos_u32,mos_u64 source,mos_u32 value,
 mos_u64 target,void *,mos_u64);
int mos_strata_graph_start(struct mos_strata_graph *,const struct mos_strata_graph_binding *);
/* Bounded owner progress of BOTH the canonical native GPU port and CPU
 * parent/children.1 means all GPU tails AND all48 CPU windows have fenced.
 * Errors never release GPU wait words or discard ambiguous ownership. */
int mos_strata_graph_poll(struct mos_strata_graph *);
/* Only a successful real graph fence, or a failure before any CPU window,
 * permits retirement. Quarantined operands need explicit device recovery. */
int mos_strata_graph_retire(struct mos_strata_graph *);
#endif
