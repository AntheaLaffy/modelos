/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_STRATA_ROLE_H
#define MODELOS_STRATA_ROLE_H
#include "strata-cpu.h"
/* Bind once at activation. Image assigns one coordinator and count distinct
 * worker roles, each already initialized with its FPU left on. Arguments and
 * context stay owned by the parent CPU Op until every child task fences. */
int mos_strata_role_phase_bind(mos_u32 count);
int mos_strata_role_phase_workers(mos_u32 count);
int mos_strata_role_worker_poll(mos_u32 index);
/* -117 means uncertain child ownership: preserve the parent and all targets;
 * halt/quarantine the Instance rather than treating it as a fenced failure. */
int mos_strata_role_tasks(void *owner,void *context,mos_u32 count,int (*task)(void *,mos_u32));
int mos_strata_role_phase_stop(void);
int mos_strata_role_phase_stopped(void);
#endif
