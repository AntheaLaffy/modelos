// SPDX-License-Identifier: MIT
/* Thin read-only virtio-blk adapter. Reuse Linux's production virtio PCI,
 * vring, scatterlist DMA and completion paths. Request layout is the existing
 * Linux virtio_blk protocol; no filesystem/inode/page-cache dependency and no
 * compute code. g485's root NVMe remains behind QEMU, not passed through. */
#include <linux/completion.h>
#include <linux/crc32.h>
#include <linux/delay.h>
#include <linux/err.h>
#include <linux/init.h>
#include <linux/kref.h>
#include <linux/kthread.h>
#include <linux/ktime.h>
#include <linux/mm.h>
#include <linux/module.h>
#include <linux/moduleparam.h>
#include <linux/mutex.h>
#include <linux/reboot.h>
#include <linux/scatterlist.h>
#include <linux/sched.h>
#include <linux/slab.h>
#include <linux/spinlock.h>
#include <linux/virtio.h>
#include <linux/virtio_blk.h>
#include <linux/virtio_config.h>
#include <linux/virtio_ids.h>
#include <linux/virtio_ring.h>
#include <linux/wait.h>
#include <linux/vmalloc.h>
#include "strata-storage.h"

#define MOS_STRATA_SEGMENTS 254
struct mos_strata_read {
	struct completion done;
	struct list_head pending;
	struct virtio_blk_outhdr header;
	struct scatterlist head_sg, status_sg;
	u8 status;
	size_t bytes;
	struct scatterlist data_sg[];
};
struct mos_strata_disk {
	struct virtio_device *device;
	struct virtqueue *queue;
	struct kref references;
	spinlock_t queue_lock;
	struct list_head pending;
	wait_queue_head_t space;
	u64 capacity, queue_epoch, read_bytes, read_requests;
	unsigned int segments, inflight, peak_inflight;
	bool dead;
};
static DEFINE_MUTEX(mos_strata_registry_lock);
static struct mos_strata_disk *mos_strata_device;

static void mos_strata_disk_release(struct kref *reference)
{
	struct mos_strata_disk *disk = container_of(reference, struct mos_strata_disk, references);
	put_device(&disk->device->dev);
	kfree(disk);
}

int mos_strata_disk_open(const char *name, struct mos_strata_disk **result)
{
	int ret = -ENODEV;
	if (!name || !result || current->mm || strcmp(name, "vda"))
		return -EINVAL;
	mutex_lock(&mos_strata_registry_lock);
	if (mos_strata_device && !READ_ONCE(mos_strata_device->dead)) {
		kref_get(&mos_strata_device->references);
		*result = mos_strata_device;
		ret = 0;
	}
	mutex_unlock(&mos_strata_registry_lock);
	return ret;
}

static void mos_strata_disk_done(struct virtqueue *queue)
{
	struct mos_strata_disk *disk = queue->vdev->priv;
	unsigned long flags;
	unsigned int length;
	struct mos_strata_read *read;
	spin_lock_irqsave(&disk->queue_lock, flags);
	while ((read = virtqueue_get_buf(queue, &length))) {
		list_del_init(&read->pending);
		disk->inflight--;
		if (read->status == VIRTIO_BLK_S_OK) {
			disk->read_bytes += read->bytes;
			disk->read_requests++;
		}
		disk->queue_epoch++;
		complete(&read->done);
	}
	wake_up_all(&disk->space);
	spin_unlock_irqrestore(&disk->queue_lock, flags);
}

int mos_strata_disk_read(struct mos_strata_disk *disk, u64 sector, void *destination, size_t bytes)
{
	struct scatterlist *lists[3];
	struct mos_strata_read *read;
	size_t done = 0;
	int ret = 0;
	if (!disk || !destination || !bytes || current->mm || bytes > (64UL << 20) ||
	    !IS_ALIGNED(bytes, 512) || !IS_ALIGNED((unsigned long)destination, 512) ||
	    sector > disk->capacity || (bytes >> 9) > disk->capacity - sector)
		return -EINVAL;
	read = kzalloc(struct_size(read, data_sg, disk->segments), GFP_KERNEL);
	if (!read)
		return -ENOMEM;
	init_completion(&read->done);
	INIT_LIST_HEAD(&read->pending);
	lists[0] = &read->head_sg;
	lists[1] = read->data_sg;
	lists[2] = &read->status_sg;
	while (done < bytes) {
		size_t submitted = 0;
		unsigned int count = 0;
		unsigned long flags;
		sg_init_table(read->data_sg, disk->segments);
		while (done + submitted < bytes && count < disk->segments) {
			void *address = (char *)destination + done + submitted;
			unsigned int offset = offset_in_page(address);
			unsigned int n = min_t(size_t, PAGE_SIZE - offset, bytes - done - submitted);
			struct page *page = is_vmalloc_addr(address) ? vmalloc_to_page(address) : virt_to_page(address);
			if (!page) { ret = -EFAULT; goto out; }
			sg_set_page(&read->data_sg[count++], page, n, offset);
			submitted += n;
		}
		sg_mark_end(&read->data_sg[count-1]);
		read->header.type = cpu_to_virtio32(disk->device, VIRTIO_BLK_T_IN);
		read->header.ioprio = 0;
		read->header.sector = cpu_to_virtio64(disk->device, sector + (done >> 9));
		read->status = VIRTIO_BLK_S_IOERR;
		read->bytes = submitted;
		sg_init_one(&read->head_sg, &read->header, sizeof(read->header));
		sg_init_one(&read->status_sg, &read->status, sizeof(read->status));
		reinit_completion(&read->done);
		for (;;) {
			u64 epoch;
			spin_lock_irqsave(&disk->queue_lock, flags);
			epoch = disk->queue_epoch;
			ret = disk->dead ? -ENODEV : virtqueue_add_sgs(disk->queue, lists, 1, 2, read, GFP_ATOMIC);
			if (!ret) {
				list_add_tail(&read->pending, &disk->pending);
				disk->inflight++;
				disk->peak_inflight = max(disk->peak_inflight, disk->inflight);
				virtqueue_kick(disk->queue);
			}
			spin_unlock_irqrestore(&disk->queue_lock, flags);
			if (ret != -ENOSPC)
				break;
			wait_event(disk->space, READ_ONCE(disk->dead) || READ_ONCE(disk->queue_epoch) != epoch);
		}
		if (ret)
			break;
		/* An accepted destination stays owned until completion or device reset.
		 * No timeout recycles pages while DMA may still be in flight. */
		wait_for_completion(&read->done);
		if (read->status != VIRTIO_BLK_S_OK) { ret = -EIO; break; }
		done += submitted;
	}
out:
	kfree(read);
	return ret;
}

void mos_strata_disk_close(struct mos_strata_disk *disk)
{
	if (disk)
		kref_put(&disk->references, mos_strata_disk_release);
}

void mos_strata_disk_stats(struct mos_strata_disk *disk, struct mos_strata_io_stats *stats)
{
	unsigned long flags;
	spin_lock_irqsave(&disk->queue_lock, flags);
	stats->read_bytes = disk->read_bytes;
	stats->read_requests = disk->read_requests;
	stats->inflight = disk->inflight;
	stats->peak_inflight = disk->peak_inflight;
	spin_unlock_irqrestore(&disk->queue_lock, flags);
}

static int mos_strata_block_probe(struct virtio_device *device)
{
	struct mos_strata_disk *disk = kzalloc(sizeof(*disk), GFP_KERNEL);
	if (!disk)
		return -ENOMEM;
	disk->device = device;
	device->priv = disk;
	spin_lock_init(&disk->queue_lock);
	INIT_LIST_HEAD(&disk->pending);
	init_waitqueue_head(&disk->space);
	kref_init(&disk->references);
	get_device(&device->dev);
	disk->queue = virtio_find_single_vq(device, mos_strata_disk_done, "strata/read");
	if (IS_ERR(disk->queue)) {
		int ret = PTR_ERR(disk->queue);
		kref_put(&disk->references, mos_strata_disk_release);
		return ret;
	}
	virtio_cread(device, struct virtio_blk_config, capacity, &disk->capacity);
	disk->segments = min_t(unsigned int, MOS_STRATA_SEGMENTS, virtqueue_get_vring_size(disk->queue)-2);
	if (virtio_has_feature(device, VIRTIO_BLK_F_SEG_MAX)) {
		u32 maximum;
		virtio_cread(device, struct virtio_blk_config, seg_max, &maximum);
		disk->segments = min_t(unsigned int, disk->segments, max_t(u32, 1, maximum));
	}
	/* Preserve queue concurrency on devices without indirect descriptors. */
	if (!virtio_has_feature(device, VIRTIO_RING_F_INDIRECT_DESC))
		disk->segments = min_t(unsigned int, disk->segments, 32);
	virtio_device_ready(device);
	mutex_lock(&mos_strata_registry_lock);
	if (mos_strata_device) {
		mutex_unlock(&mos_strata_registry_lock);
		virtio_reset_device(device);
		device->config->del_vqs(device);
		kref_put(&disk->references, mos_strata_disk_release);
		return -EBUSY;
	}
	mos_strata_device = disk;
	mutex_unlock(&mos_strata_registry_lock);
	pr_info("STRATA_BLOCK ready sectors=%llu transport=virtio-blk page_cache=none segments=%u\n", disk->capacity, disk->segments);
	return 0;
}

static void mos_strata_block_remove(struct virtio_device *device)
{
	struct mos_strata_disk *disk = device->priv;
	unsigned long flags;
	mutex_lock(&mos_strata_registry_lock);
	if (mos_strata_device == disk)
		mos_strata_device = NULL;
	spin_lock_irqsave(&disk->queue_lock, flags);
	disk->dead = true;
	spin_unlock_irqrestore(&disk->queue_lock, flags);
	mutex_unlock(&mos_strata_registry_lock);
	virtio_reset_device(device);
	virtio_synchronize_cbs(device);
	spin_lock_irqsave(&disk->queue_lock, flags);
	{
		struct mos_strata_read *read;
		while ((read = virtqueue_detach_unused_buf(disk->queue))) {
			list_del_init(&read->pending);
			disk->inflight--;
			read->status = VIRTIO_BLK_S_IOERR;
			complete(&read->done);
		}
		disk->queue_epoch++;
		wake_up_all(&disk->space);
	}
	spin_unlock_irqrestore(&disk->queue_lock, flags);
	device->config->del_vqs(device);
	kref_put(&disk->references, mos_strata_disk_release);
}

static const struct virtio_device_id mos_strata_block_ids[] = {
	{ VIRTIO_ID_BLOCK, VIRTIO_DEV_ANY_ID }, { 0 },
};
static unsigned int mos_strata_block_features[] = { VIRTIO_BLK_F_RO, VIRTIO_BLK_F_SEG_MAX };
static struct virtio_driver mos_strata_block_driver = {
	.driver.name = "modelos-strata-block", .driver.owner = THIS_MODULE,
	.id_table = mos_strata_block_ids, .feature_table = mos_strata_block_features,
	.feature_table_size = ARRAY_SIZE(mos_strata_block_features),
	.probe = mos_strata_block_probe, .remove = mos_strata_block_remove,
};
static int __init mos_strata_block_init(void)
{
	return register_virtio_driver(&mos_strata_block_driver);
}
device_initcall(mos_strata_block_init);

static unsigned long long probe_sector;
static unsigned int probe_crc;
static unsigned int probe_bytes = PAGE_SIZE;
static unsigned int probe_parallel = 1;
static bool probe_only;
module_param(probe_sector, ullong, 0400);
module_param(probe_crc, uint, 0400);
module_param(probe_bytes, uint, 0400);
module_param(probe_parallel, uint, 0400);
module_param(probe_only, bool, 0400);
struct mos_strata_probe_job {
	struct mos_strata_disk *disk;
	struct completion *start;
	struct completion done;
	void *buffer;
	u32 crc;
	int result;
};
static int mos_strata_probe_reader(void *data)
{
	struct mos_strata_probe_job *job = data;
	wait_for_completion(job->start);
	job->result = mos_strata_disk_read(job->disk, probe_sector, job->buffer, probe_bytes);
	if (!job->result) {
		job->crc = crc32_le(~0U, job->buffer, probe_bytes) ^ ~0U;
		if (job->crc != probe_crc || current->mm) job->result = -EILSEQ;
	}
	complete(&job->done);
	return 0;
}
static int mos_strata_storage_probe(void *unused)
{
	struct mos_strata_disk *disk = NULL;
	struct mos_strata_probe_job jobs[4] = {};
	DECLARE_COMPLETION_ONSTACK(start);
	unsigned short cs;
	u64 begin = 0, elapsed = 0;
	u32 crc = 0;
	int ret = -ENODEV, attempt, i, launched = 0;
	if (!probe_parallel || probe_parallel > ARRAY_SIZE(jobs) || !probe_bytes ||
	    probe_bytes > (64U << 20) || !IS_ALIGNED(probe_bytes, 512)) return -EINVAL;
	for (attempt = 0; attempt < 300 && ret; attempt++) {
		ret = mos_strata_disk_open("vda", &disk);
		if (ret) msleep(10);
	}
	for (i = 0; !ret && i < probe_parallel; i++) {
		struct task_struct *thread;
		jobs[i].disk = disk;
		jobs[i].start = &start;
		init_completion(&jobs[i].done);
		jobs[i].buffer = kvzalloc(probe_bytes, GFP_KERNEL);
		if (!jobs[i].buffer) { ret = -ENOMEM; break; }
		thread = kthread_run(mos_strata_probe_reader, &jobs[i], "strata/read%u", i);
		if (IS_ERR(thread)) { ret = PTR_ERR(thread); break; }
		launched++;
	}
	begin = ktime_get_ns();
	complete_all(&start);
	for (i = 0; i < launched; i++) {
		wait_for_completion(&jobs[i].done);
		if (!ret && jobs[i].result) ret = jobs[i].result;
	}
	elapsed = ktime_get_ns()-begin;
	crc = jobs[0].crc;
	asm volatile("mov %%cs,%0" : "=r"(cs));
	pr_info("STRATA_STORAGE result=%d cpl=%u mm=%s cpu=%u sector=%llu bytes=%u crc=%08x expected=%08x parallel=%u peak_inflight=%u read_crc_ns=%llu\n",
		ret, cs & 3, current->mm ? "present" : "none", raw_smp_processor_id(),
		probe_sector, probe_bytes, crc, probe_crc, probe_parallel, disk ? disk->peak_inflight : 0, elapsed);
	for (i = 0; i < ARRAY_SIZE(jobs); i++) kvfree(jobs[i].buffer);
	mos_strata_disk_close(disk);
	if (probe_only) kernel_power_off();
	return ret;
}
static int __init mos_strata_storage_init(void)
{
	struct task_struct *task;
	if (!probe_crc)
		return 0;
	task = kthread_create(mos_strata_storage_probe, NULL, "strata/storage");
	if (IS_ERR(task)) return PTR_ERR(task);
	kthread_bind(task, cpumask_first(cpu_online_mask));
	wake_up_process(task);
	return 0;
}
late_initcall(mos_strata_storage_init);
