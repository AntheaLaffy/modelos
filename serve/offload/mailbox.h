/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_OFFLOAD_MAILBOX_H
#define MODELOS_OFFLOAD_MAILBOX_H
#include "../core/strata-cpu.h"
/* One serialized owner; boot already enabled each AP's FPU. Bind once with
 * workers on CPUs 2..count+1 (CPU 0 owner, CPU 1 available as coordinator).
 * Resize only after the previous phase fenced. boundary comes from the
 * platform's role_next_boundary(), shared with all other role users. */
mos_u32 mos_offload_capacity(void);
int mos_offload_bind(mos_u32 count);
int mos_offload_workers(mos_u32 count,mos_u64 boundary);
/* Same production row callback signature as ExpertDispatch::cpu_tasks.
 * -117 is uncertain ownership: retain context, all outputs and roles, and
 * halt/quarantine the Instance. Other nonzero returns have fenced all rows. */
int mos_offload_tasks(void *,void *,mos_u32,int (*)(void *,mos_u32));
int mos_offload_stop(void);
int mos_offload_stopped(void);
/* Owner-posted coordinator CPU Op, serialized with the Image Move->CPU port.
 * Inputs/workspace must already be pinned. No bridge reentry from the AP.
 * A callback returns -117 for uncertain child ownership; other nonzero
 * callback returns mean all children/outputs have fenced.
 * post returns0 with a unique ticket; -117 retains code/context and roles.
 * poll:0 pending,1 done,-5 fenced task failure,-116 foreign,-117 uncertain. */
int mos_offload_coordinator_post(int (*task)(void *,mos_u32),void *,mos_u64 *ticket);
int mos_offload_coordinator_poll(mos_u64 ticket);
#endif
