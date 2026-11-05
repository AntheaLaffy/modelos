// SPDX-License-Identifier: MIT
/* Process-runtime adapters for the production host coordinator. All math is
 * linked production code. Its SysV ABI spills live caller-saved FP registers
 * across these callbacks, so callbacks may leave/re-enter FPU sections to wait.
 */
#include <asm/fpu/api.h>
#include <linux/completion.h>
#include <linux/cpu.h>
#include <linux/err.h>
#include <linux/kthread.h>
#include <linux/ktime.h>
#include <linux/mm.h>
#include <linux/mutex.h>
#include <linux/sched.h>
#include <linux/slab.h>
#include <linux/vmalloc.h>
#include <linux/wait.h>
#include "strata-dispatch-native.h"
#include "strata-cpu-pool.h"
#define MOS_DISPATCH_MAX_JOBS 96
struct mos_strata_dispatch_kernel {
	struct task_struct *task;
	struct mutex lock;
	wait_queue_head_t wait;
	struct completion done;
	unsigned int operation;
	bool fpu;
	struct mos_strata_tier_instance *instance;
	struct mos_strata_dispatch_ops ops;
	struct mos_strata_dispatch *runtime;
	struct mos_strata_dispatch_plan *plan;
	struct mos_strata_cpu_pool *pool;
	struct mos_strata_cpu_job *jobs;
	struct mos_strata_expert_workspace *workspaces;
	const float *activation;
	const int *ids;
	float *output;
	u32 layer,tokens,top;
	int result;
};
static bool mos_dispatch_leave(struct mos_strata_dispatch_kernel *owner)
{
	bool active=owner->fpu;
	if (WARN_ON_ONCE(current!=owner->task)) return false;
	if (active) {owner->fpu=false;kernel_fpu_end();}
	return active;
}
static void mos_dispatch_resume(struct mos_strata_dispatch_kernel *owner,bool active)
{
	if (active) {kernel_fpu_begin();owner->fpu=true;}
}
static void *mos_dispatch_allocate(void *opaque,mos_u64 bytes,mos_u64 alignment)
{
	struct mos_strata_dispatch_kernel *owner=opaque;
	void *base,*pointer;
	bool active;
	if (alignment<16 || alignment>PAGE_SIZE || (alignment&(alignment-1)) ||
	    bytes>SIZE_MAX-alignment-sizeof(void *)) return NULL;
	active=mos_dispatch_leave(owner);
	base=kvmalloc(bytes+alignment+sizeof(void *),GFP_KERNEL);
	pointer=base?(void *)ALIGN((unsigned long)base+sizeof(void *),alignment):NULL;
	if (pointer) ((void **)pointer)[-1]=base;
	mos_dispatch_resume(owner,active);return pointer;
}
static void mos_dispatch_release(void *opaque,void *pointer)
{
	struct mos_strata_dispatch_kernel *owner=opaque;
	bool active=mos_dispatch_leave(owner);
	if (pointer) kvfree(((void **)pointer)[-1]);
	mos_dispatch_resume(owner,active);
}
static mos_u64 mos_dispatch_now(void *opaque)
{
	return ktime_get_ns();
}
static void mos_dispatch_fatal_native(void *opaque,const char *message)
{
	panic("Strata production dispatch: %s",message);
}
static int mos_dispatch_batch(void *opaque,const struct mos_strata_dispatch_job *batch,mos_u32 count)
{
	struct mos_strata_dispatch_kernel *owner=opaque;
	bool active=mos_dispatch_leave(owner);
	unsigned int i,t;
	int ret=-EINVAL;
	if (count>MOS_DISPATCH_MAX_JOBS) goto out;
	for (i=0;i<count;i++) {
		struct mos_strata_cpu_job *job=&owner->jobs[i];
		job->phase=NULL;job->format=&batch[i].format;job->blob=batch[i].blob;job->quantized=true;
		job->tokens=batch[i].tokens;job->workspace=&owner->workspaces[i];
		if (!job->tokens || job->tokens>8) goto out;
		for (t=0;t<job->tokens;t++) {
			job->activation_q8[t]=batch[i].activation[t];job->row_output[t]=batch[i].output[t];
		}
	}
	ret=count?mos_strata_cpu_pool_run(owner->pool,owner->jobs,count):0;
out:
	mos_dispatch_resume(owner,active);return ret;
}
static int mos_dispatch_tasks(void *opaque,void *context,mos_u32 count,int (*task)(void *,mos_u32))
{
 struct mos_strata_dispatch_kernel *owner=opaque;bool active=mos_dispatch_leave(owner);int ret=-EINVAL;
 if(!task || count>MOS_DISPATCH_MAX_JOBS)goto out;
 for(unsigned n=0;n<count;n++){owner->jobs[n].phase=task;owner->jobs[n].phase_owner=context;owner->jobs[n].phase_task=n;}
 ret=count?mos_strata_cpu_pool_run(owner->pool,owner->jobs,count):0;
out:
 mos_dispatch_resume(owner,active);return ret;
}
static int mos_dispatch_thread(void *opaque)
{
	struct mos_strata_dispatch_kernel *owner=opaque;
	if (WARN_ON_ONCE(current->mm)) return -EINVAL;
	for (;;) {
		unsigned int operation;
		wait_event(owner->wait,smp_load_acquire(&owner->operation) || kthread_should_stop());
		if (kthread_should_stop()) return 0;
		operation=smp_load_acquire(&owner->operation);
		kernel_fpu_begin();owner->fpu=true;
		if (operation==1) {
			owner->runtime=mos_strata_dispatch_create(owner->instance,&owner->ops);
			owner->result=owner->runtime?0:-ENOMEM;
		} else if (operation==2) {
			owner->result=mos_strata_dispatch_run(owner->runtime,owner->layer,
				owner->activation,owner->ids,owner->tokens,owner->top,owner->output,owner->plan);
		} else {
			mos_strata_dispatch_destroy(owner->runtime);owner->runtime=NULL;owner->result=0;
		}
		owner->fpu=false;kernel_fpu_end();
		WRITE_ONCE(owner->operation,0);complete(&owner->done);
	}
}
static int mos_dispatch_command(struct mos_strata_dispatch_kernel *owner,unsigned int operation)
{
	reinit_completion(&owner->done);smp_store_release(&owner->operation,operation);
	wake_up(&owner->wait);wait_for_completion(&owner->done);return owner->result;
}
int mos_strata_dispatch_kernel_start(struct mos_strata_tier_instance *instance,
	struct mos_strata_dispatch_kernel **result)
{
	struct mos_strata_dispatch_kernel *owner;
	u64 hidden=0,ff=0;
	unsigned int i,nworkers=0,cpus[32],actor=nr_cpu_ids;
	int ret=-ENOMEM;
	if (!instance || !instance->image || !result || current->mm || !cpu_online(0)) return -EINVAL;
	/* CPU 0 runs the production coordinator; the last online CPU handles
	 * GPU doorbells/transport. Every intervening CPU is a pinned math worker.
	 * Under plan v2's offload guest this binds workers to CPUs 1..18. */
	for_each_online_cpu(i)actor=i;
	for_each_online_cpu(i)if(i && i!=actor){if(nworkers==ARRAY_SIZE(cpus))return -E2BIG;cpus[nworkers++]=i;}
	if(!nworkers)return -EINVAL;
	owner=kzalloc(sizeof(*owner),GFP_KERNEL);if (!owner) return -ENOMEM;
	mutex_init(&owner->lock);init_waitqueue_head(&owner->wait);init_completion(&owner->done);
	owner->instance=instance;
	owner->ops=(struct mos_strata_dispatch_ops){owner,mos_dispatch_allocate,mos_dispatch_release,
		mos_dispatch_now,mos_dispatch_fatal_native,mos_dispatch_batch,mos_dispatch_tasks,nworkers};
	owner->jobs=kcalloc(MOS_DISPATCH_MAX_JOBS,sizeof(*owner->jobs),GFP_KERNEL);
	owner->workspaces=kcalloc(MOS_DISPATCH_MAX_JOBS,sizeof(*owner->workspaces),GFP_KERNEL);
	if (!owner->jobs || !owner->workspaces) goto fail;
	for (i=0;i<instance->image->layers;i++) {
		hidden=max_t(u64,hidden,instance->image->formats[i].hidden_bytes);
		ff=max_t(u64,ff,instance->image->formats[i].n_ff*sizeof(float));
	}
	hidden=ALIGN(hidden,64);ff=ALIGN(ff,64);
	for (i=0;i<MOS_DISPATCH_MAX_JOBS;i++) {
		struct mos_strata_expert_workspace *w=&owner->workspaces[i];
		w->hidden_q8_stride=hidden;w->hidden_f32_stride=ff;
		w->hidden_q8=kvzalloc(8*hidden,GFP_KERNEL);w->hidden_f32=kvzalloc(8*ff,GFP_KERNEL);
		if (!w->hidden_q8 || !w->hidden_f32) goto fail;
	}
	ret=mos_strata_cpu_pool_start(cpus,nworkers,&owner->pool);if (ret) goto fail;
	owner->task=kthread_create(mos_dispatch_thread,owner,"strata/host0");
	if (IS_ERR(owner->task)) {ret=PTR_ERR(owner->task);owner->task=NULL;goto fail;}
	kthread_bind(owner->task,0);wake_up_process(owner->task);
	mutex_lock(&owner->lock);ret=mos_dispatch_command(owner,1);mutex_unlock(&owner->lock);
	if (ret) goto fail;
	pr_info("STRATA_CPU_BIND coordinator=0 actor=%u expert_workers=%u online_vcpus=%u cpl=0 mm=none\n",actor,nworkers,num_online_cpus());
	*result=owner;return 0;
fail:
	mos_strata_dispatch_kernel_stop(owner);return ret;
}
int mos_strata_dispatch_kernel_run(struct mos_strata_dispatch_kernel *owner,mos_u32 layer,
	const float *activation,const int *ids,mos_u32 tokens,mos_u32 top,float *output)
{
	return mos_strata_dispatch_kernel_plan(owner,layer,activation,ids,tokens,top,output,NULL);
}
int mos_strata_dispatch_kernel_plan(struct mos_strata_dispatch_kernel *owner,mos_u32 layer,
	const float *activation,const int *ids,mos_u32 tokens,mos_u32 top,float *output,
	struct mos_strata_dispatch_plan *plan)
{
	int ret;
	if (!owner || current->mm) return -EINVAL;
	mutex_lock(&owner->lock);owner->layer=layer;owner->activation=activation;
	owner->ids=ids;owner->tokens=tokens;owner->top=top;owner->output=output;
	owner->plan=plan;ret=mos_dispatch_command(owner,2);owner->plan=NULL;
	mutex_unlock(&owner->lock);return ret;
}
void mos_strata_dispatch_kernel_stop(struct mos_strata_dispatch_kernel *owner)
{
	unsigned int i;
	if (!owner) return;
	if (owner->task) {
		mutex_lock(&owner->lock);mos_dispatch_command(owner,3);mutex_unlock(&owner->lock);
		kthread_stop(owner->task);
	}
	mos_strata_cpu_pool_stop(owner->pool);
	if (owner->workspaces) for (i=0;i<MOS_DISPATCH_MAX_JOBS;i++) {
		kvfree(owner->workspaces[i].hidden_q8);kvfree(owner->workspaces[i].hidden_f32);
	}
	kfree(owner->jobs);kfree(owner->workspaces);kfree(owner);
}
