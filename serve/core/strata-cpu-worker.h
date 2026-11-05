/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_STRATA_CPU_WORKER_H
#define MODELOS_STRATA_CPU_WORKER_H
#include <linux/completion.h>
#include "strata-cpu.h"
struct mos_strata_cpu_worker;
/* Instance owns all pointed-to storage until done is signalled. No buffer may
 * be evicted, unmapped or submitted elsewhere before that fence. */
struct mos_strata_cpu_job {
	const struct mos_strata_expert_format *format;
	const void *blob;
	const float *activation;
	const void *activation_q8[8];
	float *row_output[8];
	bool quantized;
	int (*phase)(void *,mos_u32);void *phase_owner;mos_u32 phase_task;
	float *output;
	unsigned int tokens;
	struct mos_strata_expert_workspace *workspace;
	struct completion done;
	int result;
	u64 compute_ns;
	unsigned int cpu, cpl;
	bool user_mm;
};
/* Pool adapter calls this only on a pinned, ISA-qualified kernel thread. */
void mos_strata_cpu_execute(struct mos_strata_cpu_job *job);
int mos_strata_cpu_start(unsigned int cpu, struct mos_strata_cpu_worker **result);
int mos_strata_cpu_submit(struct mos_strata_cpu_worker *worker, struct mos_strata_cpu_job *job);
void mos_strata_cpu_stop(struct mos_strata_cpu_worker *worker);
#endif
