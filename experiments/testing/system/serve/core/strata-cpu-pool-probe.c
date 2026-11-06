// SPDX-License-Identifier: MIT
/* Component milestone: real mixed expert jobs through the epoch-tagged pool.
 * Model bytes load before dispatch; this does not measure disk offload or LLMs. */
#include <linux/crc32.h>
#include <linux/cpu.h>
#include <linux/delay.h>
#include <linux/err.h>
#include <linux/init.h>
#include <linux/kthread.h>
#include <linux/moduleparam.h>
#include <linux/reboot.h>
#include <linux/slab.h>
#include <linux/vmalloc.h>
#include "strata-storage.h"
#include "strata-cpu-pool.h"
#include "cpu-probe-data.h"
#ifdef MOS_PROBE_CASES
static bool run;
module_param(run,bool,0400);
static int mos_strata_pool_probe(void *unused)
{
	struct mos_strata_cpu_pool *pool=NULL;
	struct mos_strata_disk *disk=NULL;
	struct mos_strata_reader reader={};
	struct mos_strata_cpu_job *jobs=NULL;
	struct mos_strata_expert_workspace *workspaces=NULL;
	void *blobs[MOS_PROBE_CASES]={};
	float *input=NULL;
	unsigned int cpus[2],ci,wi,i,round,passed=0;
	int ret=-ENOMEM,attempt;
	jobs=kcalloc(2*MOS_PROBE_CASES,sizeof(*jobs),GFP_KERNEL);
	workspaces=kcalloc(2*MOS_PROBE_CASES,sizeof(*workspaces),GFP_KERNEL);
	input=kmemdup(mos_probe_input,sizeof(mos_probe_input),GFP_KERNEL);
	reader.capacity=1U<<20;reader.scratch=vzalloc(reader.capacity);
	if (!jobs || !workspaces || !input || !reader.scratch) goto out;
	ret=-ENODEV;
	for (attempt=0;attempt<300 && ret;attempt++) {
		ret=mos_strata_disk_open("vda",&disk);if (ret) msleep(10);
	}
	if (ret) goto out;
	reader.disk=disk;ret=mos_strata_file_validate(&mos_mixed_file);
	if (ret) goto out;
	for (ci=0;ci<MOS_PROBE_CASES;ci++) {
		const struct mos_strata_expert_format *f=&mos_probe_formats[ci];
		blobs[ci]=vzalloc(f->blob_bytes);ret=-ENOMEM;
		if (!blobs[ci]) goto out;
		for (i=0;i<3;i++) {
			const struct mos_probe_segment *seg=&mos_probe_segments[ci][i];
			ret=mos_strata_file_read(&reader,&mos_mixed_file,seg->file_offset,
				(char *)blobs[ci]+seg->blob_offset,seg->bytes);
			if (ret) goto out;
		}
		for (wi=0;wi<2;wi++) {
			unsigned int n=2*ci+wi,nt=wi?8:1;
			struct mos_strata_expert_workspace *w=&workspaces[n];
			struct mos_strata_cpu_job *job=&jobs[n];
			w->activation_stride=ALIGN(f->act_bytes,64);
			w->hidden_q8_stride=ALIGN(f->hidden_bytes,64);
			w->hidden_f32_stride=f->n_ff*sizeof(float);
			w->activation_q8=kvzalloc(nt*w->activation_stride,GFP_KERNEL);
			w->hidden_q8=kvzalloc(nt*w->hidden_q8_stride,GFP_KERNEL);
			w->hidden_f32=kvzalloc(nt*w->hidden_f32_stride,GFP_KERNEL);
			job->output=kvzalloc(nt*f->n_embd*sizeof(float),GFP_KERNEL);
			ret=-ENOMEM;
			if (!w->activation_q8 || !w->hidden_q8 || !w->hidden_f32 || !job->output) goto out;
			job->format=f;job->blob=blobs[ci];job->activation=input;
			job->tokens=nt;job->workspace=w;
		}
	}
	cpus[1]=cpumask_last(cpu_online_mask);
	cpus[0]=cpumask_first(cpu_online_mask);
	ret=mos_strata_cpu_pool_start(cpus,2,&pool);if (ret) goto out;
	for (round=0;round<2;round++) {
		unsigned int count=round?3:2*MOS_PROBE_CASES;
		for (i=0;i<count;i++) memset(jobs[i].output,0,jobs[i].tokens*jobs[i].format->n_embd*sizeof(float));
		ret=mos_strata_cpu_pool_run(pool,jobs,count);if (ret) goto out;
		for (i=0;i<count;i++) {
			u32 crc=crc32_le(~0U,jobs[i].output,jobs[i].tokens*jobs[i].format->n_embd*sizeof(float))^~0U;
			if (jobs[i].cpl || jobs[i].user_mm || crc!=mos_probe_expected[i/2][i%2]) {ret=-EILSEQ;goto out;}
			passed++;
		}
	}
	ret=0;
out:
	pr_info("STRATA_CPU_POOL result=%d workers=2 epochs=2 checked_jobs=%u cpl=0 mm=none no_gpu=1 no_tcp=1 no_token_gate=1\n",ret,passed);
	mos_strata_cpu_pool_stop(pool);mos_strata_disk_close(disk);
	if (workspaces) for (i=0;i<2*MOS_PROBE_CASES;i++) {
		kvfree(workspaces[i].activation_q8);kvfree(workspaces[i].hidden_q8);kvfree(workspaces[i].hidden_f32);
	}
	if (jobs) for (i=0;i<2*MOS_PROBE_CASES;i++) kvfree(jobs[i].output);
	for (ci=0;ci<MOS_PROBE_CASES;ci++) vfree(blobs[ci]);
	vfree(reader.scratch);kfree(input);kfree(jobs);kfree(workspaces);
	kernel_power_off();return ret;
}
static int __init mos_strata_pool_probe_init(void)
{
	struct task_struct *task;
	if (!run) return 0;
	task=kthread_create(mos_strata_pool_probe,NULL,"strata/pool-probe");
	if (IS_ERR(task)) return PTR_ERR(task);
	kthread_bind(task,cpumask_first(cpu_online_mask));wake_up_process(task);return 0;
}
late_initcall(mos_strata_pool_probe_init);
#endif
