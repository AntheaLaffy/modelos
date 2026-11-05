/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_STRATA_DISPATCH_NATIVE_H
#define MODELOS_STRATA_DISPATCH_NATIVE_H
#include "strata-dispatch.h"
struct mos_strata_dispatch_kernel;
int mos_strata_dispatch_kernel_start(struct mos_strata_tier_instance *,
	struct mos_strata_dispatch_kernel **);
int mos_strata_dispatch_kernel_run(struct mos_strata_dispatch_kernel *,mos_u32,
	const float *,const int *,mos_u32,mos_u32,float *);
int mos_strata_dispatch_kernel_plan(struct mos_strata_dispatch_kernel *,mos_u32,
	const float *,const int *,mos_u32,mos_u32,float *,struct mos_strata_dispatch_plan *);
void mos_strata_dispatch_kernel_stop(struct mos_strata_dispatch_kernel *);
#endif
