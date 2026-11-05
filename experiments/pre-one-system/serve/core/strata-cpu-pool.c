// SPDX-License-Identifier: MIT
/* Kernel-thread/wait adapters around Strata's unchanged epoch-tagged claim.
 * Arithmetic is the existing production object; no allocation in FPU sections. */
#include <asm/cpufeature.h>
#include <linux/atomic.h>
#include <linux/cpu.h>
#include <linux/err.h>
#include <linux/kthread.h>
#include <linux/mutex.h>
#include <linux/sched.h>
#include <linux/slab.h>
#include <linux/wait.h>
#include "strata-cpu-pool.h"
struct mos_strata_pool_worker {
	struct task_struct *task;
	struct mos_strata_cpu_pool *pool;
};
struct mos_strata_cpu_pool {
	u64 head ____cacheline_aligned;
	u32 epoch;
	unsigned int count;
	bool stopping;
	struct mutex lock;
	wait_queue_head_t wait;
	struct completion drained;
	atomic_t active;
	struct mos_strata_cpu_job *jobs;
	struct mos_strata_pool_worker workers[];
};
static int mos_strata_pool_thread(void *data)
{
	struct mos_strata_cpu_pool *pool=((struct mos_strata_pool_worker *)data)->pool;
	u32 seen=0;
	if (WARN_ON_ONCE(current->mm)) return -EINVAL;
	for (;;) {
		u32 epoch;
		int i;
		wait_event(pool->wait,smp_load_acquire(&pool->epoch)!=seen ||
			READ_ONCE(pool->stopping) || kthread_should_stop());
		if (READ_ONCE(pool->stopping) || kthread_should_stop()) return 0;
		epoch=smp_load_acquire(&pool->epoch);
		seen=epoch;
		while ((i=mos_strata_pool_claim(&pool->head,epoch))>=0) {
			struct mos_strata_cpu_job *job=&pool->jobs[i];
			mos_strata_cpu_execute(job);
			complete(&job->done);
		}
		/* The host cannot reset a batch while any worker can still claim it. */
		if (atomic_dec_and_test(&pool->active)) complete(&pool->drained);
	}
}
int mos_strata_cpu_pool_start(const unsigned int *cpus,unsigned int count,
	struct mos_strata_cpu_pool **result)
{
	struct mos_strata_cpu_pool *pool;
	unsigned int i,j;
	int ret;
	if (!cpus || !result || !count || count>num_online_cpus() || current->mm ||
	    !boot_cpu_has(X86_FEATURE_AVX2) || !boot_cpu_has(X86_FEATURE_FMA) ||
	    !boot_cpu_has(X86_FEATURE_F16C)) return -EINVAL;
	for (i=0;i<count;i++) {
		if (!cpu_online(cpus[i])) return -EINVAL;
		for (j=0;j<i;j++) if (cpus[j]==cpus[i]) return -EINVAL;
	}
	pool=kzalloc(struct_size(pool,workers,count),GFP_KERNEL);
	if (!pool) return -ENOMEM;
	mutex_init(&pool->lock);init_waitqueue_head(&pool->wait);
	init_completion(&pool->drained);
	for (i=0;i<count;i++) {
		pool->workers[i].pool=pool;
		pool->workers[i].task=kthread_create(mos_strata_pool_thread,&pool->workers[i],
			"strata/pool%u",cpus[i]);
		if (IS_ERR(pool->workers[i].task)) {
			ret=PTR_ERR(pool->workers[i].task);
			pool->workers[i].task=NULL;
			mos_strata_cpu_pool_stop(pool);return ret;
		}
		pool->count++;
		kthread_bind(pool->workers[i].task,cpus[i]);
		wake_up_process(pool->workers[i].task);
	}
	*result=pool;return 0;
}
int mos_strata_cpu_pool_run(struct mos_strata_cpu_pool *pool,
	struct mos_strata_cpu_job *jobs,unsigned int count)
{
	unsigned int i;
	u32 epoch;
	int ret=0;
	if (!pool || !jobs || !count || count>0xffff || current->mm) return -EINVAL;
	mutex_lock(&pool->lock);
	if (pool->stopping) {ret=-ESHUTDOWN;goto out;}
	for (i=0;i<count;i++) {
		if (!jobs[i].phase && (!jobs[i].format || !jobs[i].blob || !jobs[i].workspace ||
		    (!jobs[i].quantized && (!jobs[i].activation || !jobs[i].output)))) {ret=-EINVAL;goto out;}
	}
	for (i=0;i<count;i++) init_completion(&jobs[i].done);
	reinit_completion(&pool->drained);pool->jobs=jobs;
	atomic_set(&pool->active,pool->count);
	epoch=pool->epoch+1;
	mos_strata_pool_publish(&pool->head,epoch,count);
	smp_store_release(&pool->epoch,epoch);wake_up_all(&pool->wait);
	wait_for_completion(&pool->drained);
	for (i=0;i<count;i++) if (!ret && jobs[i].result) ret=jobs[i].result;
	pool->jobs=NULL;
out:
	mutex_unlock(&pool->lock);return ret;
}
void mos_strata_cpu_pool_stop(struct mos_strata_cpu_pool *pool)
{
	unsigned int i;
	if (!pool) return;
	mutex_lock(&pool->lock);WRITE_ONCE(pool->stopping,true);
	wake_up_all(&pool->wait);mutex_unlock(&pool->lock);
	for (i=0;i<pool->count;i++) kthread_stop(pool->workers[i].task);
	kfree(pool);
}
