/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_STRATA_CPU_POOL_H
#define MODELOS_STRATA_CPU_POOL_H
#include "strata-cpu-worker.h"
struct mos_strata_cpu_pool;
/* Instance owns job buffers and preallocated scratch through the batch fence.
 * Every worker must leave the old epoch before another batch is published. */
int mos_strata_cpu_pool_start(const unsigned int *cpus,unsigned int count,
	struct mos_strata_cpu_pool **result);
int mos_strata_cpu_pool_run(struct mos_strata_cpu_pool *pool,
	struct mos_strata_cpu_job *jobs,unsigned int count);
void mos_strata_cpu_pool_stop(struct mos_strata_cpu_pool *pool);
/* Generated from unchanged production epoch/claim code; integer atomics only. */
int mos_strata_pool_claim(u64 *head,u32 epoch);
void mos_strata_pool_publish(u64 *head,u32 epoch,u32 count);
#endif
