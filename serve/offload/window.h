/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_OFFLOAD_WINDOW_H
#define MODELOS_OFFLOAD_WINDOW_H
#include "../core/strata-dispatch.h"
/* One Instance owns these coherent mapped GPU handshake words and all views.
 * The owner calls bind/inputs/PLE; only production dispatch runs on core1.
 * A post returns0 accepted,-16 busy with no ownership, or a fenced error.
 * Its poll returns0 pending,1 fenced success,negative fenced failure, or-117
 * uncertain ownership. Every callback and borrowed view outlives retirement.
 * inputs must pin routed cold experts before CPU dispatch: no disk or owner
 * ObjectMemory bridge reentry from the coordinator. PLE is after layer0 A/B
 * publication but before its CPU-finished flag, matching production ordering. */
struct mos_strata_window_binding {
 struct mos_strata_dispatch *dispatch;
 volatile mos_u32 *seq,*flag,*a,*b;
 const float *input;
 const int *ids;
 float *output;
 mos_u32 layers,rows,top_k;
 void *owner;
 int (*bind)(void *,mos_u32,struct mos_strata_dispatch_plan *);
 int (*inputs_post)(void *,mos_u32);
 int (*inputs_poll)(void *,mos_u32);
 /* After the CPU parent AND all children fence, release only its CPU borrow.
  * GPU mapping/object leases still outlive the actual graph release. Return
  *0 done,-16 retry while retaining the borrow,anything else quarantines it. */
 int (*inputs_put)(void *,mos_u32);
 int (*ple_post)(void *);
 int (*ple_poll)(void *);
};
enum mos_strata_window_state {
 MOS_WINDOW_IDLE,MOS_WINDOW_READY,MOS_WINDOW_INPUT_POST,MOS_WINDOW_INPUT_POLL,
 MOS_WINDOW_CPU_POST,MOS_WINDOW_CPU_POLL,MOS_WINDOW_INPUT_PUT,MOS_WINDOW_PLE_POST,MOS_WINDOW_PLE_POLL,
 MOS_WINDOW_PUBLISH,MOS_WINDOW_COMPLETE,MOS_WINDOW_FAILED,MOS_WINDOW_QUARANTINED
};
struct mos_strata_window {
 struct mos_strata_window_binding binding;
 struct mos_strata_dispatch_plan plan;
 mos_u64 ticket;
 mos_u32 served;
 enum mos_strata_window_state state;
 int result,cpu_result;
};
/* Zero-initialize storage once; reset device words only after graph fences.
 * start never manufactures GPU progress or resets live completion words. */
int mos_strata_window_start(struct mos_strata_window *,const struct mos_strata_window_binding *);
/* Bounded owner progress:0 pending,1 all CPU layers fenced,negative error.
 * Even1 is NOT a GPU graph/output fence. Errors never forge GPU release words. */
int mos_strata_window_poll(struct mos_strata_window *);
/* Caller must first fence/quarantine the GPU graph using these views. Failed
 * or completed CPU windows may retire only after that external graph fence.
 * Uncertain CPU/input/PLE ownership cannot retire, even if the GPU stopped. */
int mos_strata_window_retire(struct mos_strata_window *);
#endif
