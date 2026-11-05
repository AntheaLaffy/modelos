// SPDX-License-Identifier: MIT
/* Scheduling/FPU glue only; expert arithmetic is pinned production Strata. */
#include <asm/cpufeature.h>
#include <asm/fpu/api.h>
#include <linux/cpu.h>
#include <linux/err.h>
#include <linux/kthread.h>
#include <linux/ktime.h>
#include <linux/mm_types.h>
#include <linux/mutex.h>
#include <linux/sched.h>
#include <linux/slab.h>
#include <linux/wait.h>
#include "strata-cpu-worker.h"

struct mos_strata_cpu_worker {
	struct task_struct *task;
	struct mutex lock;
	wait_queue_head_t wait;
	struct mos_strata_cpu_job *job;
	bool stopping;
};

void mos_strata_cpu_execute(struct mos_strata_cpu_job *job)
{
	u64 start;
	unsigned short cs;

	/* Allocation, block reads and waits happen before this section. */
	start = ktime_get_ns();
	kernel_fpu_begin();
	if(job->phase)job->result=job->phase(job->phase_owner,job->phase_task);
	else if (job->quantized)
		job->result=mos_strata_expert_iq_quantized(job->format,job->blob,
			job->activation_q8,job->tokens,job->row_output,job->workspace);
	else if (job->format->gu_type == 40 && job->format->down_type == 40)
		job->result = mos_strata_expert_nvfp4(job->format, job->blob,
			job->activation, job->tokens, job->output, job->workspace);
	else
		job->result = mos_strata_expert_iq(job->format, job->blob,
			job->activation, job->tokens, job->output, job->workspace);
	kernel_fpu_end();
	job->compute_ns = ktime_get_ns()-start;
	asm volatile("mov %%cs,%0" : "=r"(cs));
	job->cpu = raw_smp_processor_id();
	job->cpl = cs & 3;
	job->user_mm = current->mm != NULL;
}

static int mos_strata_cpu_thread(void *data)
{
	struct mos_strata_cpu_worker *worker = data;

	if (WARN_ON_ONCE(current->mm))
		return -EINVAL;
	for (;;) {
		struct mos_strata_cpu_job *job;

		wait_event(worker->wait, READ_ONCE(worker->job) || kthread_should_stop());
		mutex_lock(&worker->lock);
		job = worker->job;
		if (!job) {
			mutex_unlock(&worker->lock);
			if (kthread_should_stop())
				return 0;
			continue;
		}
		mutex_unlock(&worker->lock);
		mos_strata_cpu_execute(job);
		mutex_lock(&worker->lock);
		worker->job = NULL;
		/* Publish under the mutex: an Instance may free the job at this fence. */
		complete(&job->done);
		mutex_unlock(&worker->lock);
		cond_resched();
	}
}

int mos_strata_cpu_start(unsigned int cpu, struct mos_strata_cpu_worker **result)
{
	struct mos_strata_cpu_worker *worker;

	if (!result || current->mm || !cpu_online(cpu) ||
	    !boot_cpu_has(X86_FEATURE_AVX2) || !boot_cpu_has(X86_FEATURE_FMA) ||
	    !boot_cpu_has(X86_FEATURE_F16C))
		return -EINVAL;
	worker = kzalloc(sizeof(*worker), GFP_KERNEL);
	if (!worker)
		return -ENOMEM;
	mutex_init(&worker->lock);
	init_waitqueue_head(&worker->wait);
	worker->task = kthread_create(mos_strata_cpu_thread, worker, "strata/cpu%u", cpu);
	if (IS_ERR(worker->task)) {
		int ret = PTR_ERR(worker->task);
		kfree(worker);
		return ret;
	}
	kthread_bind(worker->task, cpu);
	wake_up_process(worker->task);
	*result = worker;
	return 0;
}

int mos_strata_cpu_submit(struct mos_strata_cpu_worker *worker, struct mos_strata_cpu_job *job)
{
	int ret = 0;

	if (!worker || !job || !job->format || current->mm)
		return -EINVAL;
	mutex_lock(&worker->lock);
	if (worker->stopping)
		ret = -ESHUTDOWN;
	else if (worker->job)
		ret = -EBUSY;
	else {
		init_completion(&job->done);
		worker->job = job;
		wake_up(&worker->wait);
	}
	mutex_unlock(&worker->lock);
	return ret;
}

void mos_strata_cpu_stop(struct mos_strata_cpu_worker *worker)
{
	if (!worker)
		return;
	mutex_lock(&worker->lock);
	worker->stopping = true;
	mutex_unlock(&worker->lock);
	/* Stop drains the accepted job; Instance buffers remain owned until done. */
	kthread_stop(worker->task);
	kfree(worker);
}
