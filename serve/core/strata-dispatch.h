/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_STRATA_DISPATCH_H
#define MODELOS_STRATA_DISPATCH_H
#include "../offload/residency.h"
struct mos_strata_dispatch_job {
	struct mos_strata_expert_format format;
	const void *blob;
	mos_u32 tokens;
	const void *activation[8];
	float *output[8];
};
/* Callbacks belong to the Instance's pinned coordinator. Kernel adapters leave
 * FPU sections before allocation, release or pool waits and re-enter afterward.
 * Entry is serialized; this first adapter supports resident experts, one GPU.
 */
struct mos_strata_dispatch_ops {
	void *owner;
	void *(*allocate)(void *,mos_u64,mos_u64);
	void (*release)(void *,void *);
	mos_u64 (*now_ns)(void *);
	void (*fatal)(void *,const char *);
	int (*cpu_batch)(void *,const struct mos_strata_dispatch_job *,mos_u32);
	int (*cpu_tasks)(void *,void *,mos_u32,int (*)(void *,mos_u32));
	mos_u32 workers;
};
struct mos_strata_dispatch;
/* Borrowed mapped plan arrays, validated by Image admission. Modes 1/2 keep
 * existing direct/copy kernels inside the captured graph; mode 0 needs a DMA
 * adapter and is rejected here. Callbacks publish A/B, never GPU arithmetic. */
struct mos_strata_dispatch_plan {
	int *counts,*start,*dst,*tok,*start2;
	mos_u64 *ptr,*ptr2,*dst2;
	mos_u64 staging,cache_base,cache_blob;
	mos_u32 staging_cap,cap,pcie_mode,pcie_num;
	void *owner;
	void (*publish)(void *);
	void (*fetch_complete)(void *);
};
#ifdef __cplusplus
extern "C" {
#endif
mos_u64 mos_strata_dispatch_phase_rows(void *context);
struct mos_strata_dispatch *mos_strata_dispatch_create(
	struct mos_strata_tier_instance *,const struct mos_strata_dispatch_ops *);
/* Rebuild the production port's immutable slot views at a fenced placement
 * publication, never once per layer dispatch. cache_base names the pool. */
int mos_dispatch_publish_placement(struct mos_strata_dispatch *,mos_u64 cache_base);
/* CPU contributions only; resident GPU rows are zero, like the production
 * coordinator before the GPU combine. No graph/TCP/token serving in this API. */
int mos_strata_dispatch_cpu(struct mos_strata_dispatch *,mos_u32,const float *,
	const int *,mos_u32,mos_u32,float *);
int mos_strata_dispatch_run(struct mos_strata_dispatch *,mos_u32,const float *,
	const int *,mos_u32,mos_u32,float *,struct mos_strata_dispatch_plan *);
void mos_strata_dispatch_destroy(struct mos_strata_dispatch *);
#ifdef __cplusplus
}
#endif
#endif
