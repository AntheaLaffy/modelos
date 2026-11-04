// SPDX-License-Identifier: MIT
/* Component milestone, not a model or token result. One real packed expert,
 * one fixed synthetic f32 input, same production object as the Linux control. */
#include <linux/crc32.h>
#include <linux/cpu.h>
#include <linux/delay.h>
#include <linux/err.h>
#include <linux/init.h>
#include <linux/kthread.h>
#include <linux/ktime.h>
#include <linux/mm.h>
#include <linux/moduleparam.h>
#include <linux/reboot.h>
#include <linux/slab.h>
#include <linux/vmalloc.h>
#include "strata-storage.h"
#include "strata-cpu-worker.h"
#include "cpu-probe-data.h"

static bool run;
module_param(run, bool, 0400);

static int mos_strata_cpu_probe_thread(void *unused)
{
	const struct mos_strata_expert_format *f = &mos_probe_format;
	struct mos_strata_disk *disk = NULL;
	struct mos_strata_cpu_worker *worker = NULL;
	struct mos_strata_expert_workspace workspace = {};
	struct mos_strata_cpu_job job = {};
	struct mos_strata_reader reader = {};
	struct mos_strata_io_stats before = {}, after = {};
	#ifdef MOS_PROBE_BANK_BYTES
	size_t storage_bytes = MOS_PROBE_BANK_BYTES;
#else
	size_t storage_bytes = PAGE_ALIGN(f->blob_bytes);
#endif
	void *blob = vzalloc(storage_bytes);
	float *input = kmemdup(mos_probe_input, sizeof(mos_probe_input), GFP_KERNEL);
	float *output = kvzalloc(f->n_embd*sizeof(float), GFP_KERNEL);
	u32 crc = 0;
	u64 io_ns = 0;
	int ret = -ENOMEM, attempt;

	reader.scratch = vzalloc(1U<<20);
	reader.capacity = 1U<<20;
	workspace.activation_q8 = kvzalloc(f->act_bytes, GFP_KERNEL);
	workspace.hidden_q8 = kvzalloc(f->hidden_bytes, GFP_KERNEL);
	workspace.hidden_f32 = kvzalloc(f->n_ff*sizeof(float), GFP_KERNEL);
	workspace.activation_stride = f->act_bytes;
	workspace.hidden_q8_stride = f->hidden_bytes;
	workspace.hidden_f32_stride = f->n_ff*sizeof(float);
	if (!blob || !input || !output || !reader.scratch || !workspace.activation_q8 ||
	    !workspace.hidden_q8 || !workspace.hidden_f32)
		goto out;
	ret = -ENODEV;
	for (attempt = 0; attempt < 300 && ret; attempt++) {
		ret = mos_strata_disk_open("vda", &disk);
		if (ret) msleep(10);
	}
	if (ret) goto out;
	mos_strata_disk_stats(disk, &before);
	io_ns = ktime_get_ns();
	reader.disk = disk;
	#ifdef MOS_PROBE_BANK_BYTES
	ret = mos_strata_bank_restore(&reader,mos_probe_registry,ARRAY_SIZE(mos_probe_registry),
		mos_probe_refs,ARRAY_SIZE(mos_probe_refs),blob,storage_bytes);
#else
	ret = mos_strata_file_validate(&mos_probe_file);
	if (!ret) ret = mos_strata_file_read(&reader, &mos_probe_file, 0, blob, f->blob_bytes);
#endif
	io_ns = ktime_get_ns()-io_ns;
	mos_strata_disk_stats(disk, &after);
	if (ret) goto out;
	ret = mos_strata_cpu_start(cpumask_last(cpu_online_mask), &worker);
	if (ret) goto out;
	job.format = f; job.blob = blob; job.activation = input;
	job.output = output; job.tokens = 1; job.workspace = &workspace;
	ret = mos_strata_cpu_submit(worker, &job);
	if (ret) goto out;
	wait_for_completion(&job.done);
	ret = job.result;
	if (!ret) {
		crc = crc32_le(~0U, output, f->n_embd*sizeof(float)) ^ ~0U;
		if (crc != MOS_PROBE_OUTPUT_CRC) ret = -EILSEQ;
	}
out:
	pr_info("STRATA_CPU result=%d cpl=%u mm=%s cpu=%u activation_rows=1 n_embd=%u n_ff=%u crc=%08x expected=%08x compute_ns=%llu io_ns=%llu io_bytes=%llu expert_bytes=%llu bank_bytes=%zu disk_requests=%llu\n",
		ret, job.cpl, job.user_mm ? "present" : "none", job.cpu, f->n_embd, f->n_ff,
		crc, MOS_PROBE_OUTPUT_CRC, job.compute_ns, io_ns, after.read_bytes-before.read_bytes,
		f->blob_bytes, storage_bytes, after.read_requests-before.read_requests);
	mos_strata_cpu_stop(worker);
	mos_strata_disk_close(disk);
	vfree(reader.scratch);
	vfree(blob); kfree(input); kvfree(output);
	kvfree(workspace.activation_q8); kvfree(workspace.hidden_q8); kvfree(workspace.hidden_f32);
	kernel_power_off();
	return ret;
}

static int __init mos_strata_cpu_probe_init(void)
{
	struct task_struct *thread;
	if (!run) return 0;
	thread = kthread_create(mos_strata_cpu_probe_thread, NULL, "strata/cpu-probe");
	if (IS_ERR(thread)) return PTR_ERR(thread);
	kthread_bind(thread, cpumask_first(cpu_online_mask));
	wake_up_process(thread);
	return 0;
}
late_initcall(mos_strata_cpu_probe_init);
