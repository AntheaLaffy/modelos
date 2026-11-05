/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_STRATA_DISPATCH_ROLE_H
#define MODELOS_STRATA_DISPATCH_ROLE_H
#include "strata-dispatch.h"
/* Instance-owned services. Memory belongs to admitted model objects/arenas,
 * never Linux allocation. roles() returns after the requested core roles are
 * acknowledged at this Step boundary; no descriptor may remain on a released
 * core. The fixed coordinator executes the production host code with FPU on.
 * Bind the shared role phase pool once before activating any Instance. */
struct mos_strata_role_services {
 void *owner;
 void *(*allocate)(void *,mos_u64,mos_u64);
 void (*release)(void *,void *);
 mos_u64 (*now_ns)(void *);
 void (*fatal)(void *,const char *);
 int (*roles)(void *,mos_u32,mos_u64);
 mos_u32 (*available)(void *);
 mos_u32 (*choose)(void *,mos_u64,mos_u32);
 mos_u32 limit;
};
struct mos_strata_role_runtime {
 struct mos_strata_role_services services;
 struct mos_strata_dispatch_ops ops;
 struct mos_strata_dispatch *dispatch;
 mos_u64 boundary;
 int busy;
};
/* Caller owns runtime storage and every plan/input/output through the parent
 * CPU Op fence. Multiple Instances share the coordinator serially, not as tasks.
 * Runtime destruction releases dispatcher metadata only after all child Steps. */
int mos_strata_role_runtime_start(struct mos_strata_role_runtime *,
 struct mos_strata_tier_instance *,const struct mos_strata_role_services *);
int mos_strata_role_runtime_run(struct mos_strata_role_runtime *,mos_u64 boundary,
 mos_u32 layer,const float *,const int *,mos_u32 tokens,mos_u32 top,float *,
 struct mos_strata_dispatch_plan *);
int mos_strata_role_runtime_stop(struct mos_strata_role_runtime *);
#endif
