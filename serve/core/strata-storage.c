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
#include <linux/vmalloc.h>
#include "strata-storage.h"

#define MOS_STRATA_SEGMENTS 32
struct mos_strata_disk {
	struct virtio_device *device;
	struct virtqueue *queue;
	struct kref references;
	struct mutex read_lock;
	spinlock_t queue_lock;
	struct completion done;
	struct virtio_blk_outhdr header;
	struct scatterlist head_sg, data_sg[MOS_STRATA_SEGMENTS], status_sg;
	u64 capacity;
	u8 status;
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
	spin_lock_irqsave(&disk->queue_lock, flags);
	while (virtqueue_get_buf(queue, &length))
		complete(&disk->done);
	spin_unlock_irqrestore(&disk->queue_lock, flags);
}

int mos_strata_disk_read(struct mos_strata_disk *disk, u64 sector, void *destination, size_t bytes)
{
	struct scatterlist *lists[3];
	size_t done = 0;
	int ret = 0;
	if (!disk || !destination || !bytes || current->mm || bytes > (64UL << 20) ||
	    !IS_ALIGNED(bytes, 512) || !IS_ALIGNED((unsigned long)destination, 512) ||
	    sector > disk->capacity || (bytes >> 9) > disk->capacity - sector)
		return -EINVAL;
	lists[0] = &disk->head_sg;
	lists[1] = disk->data_sg;
	lists[2] = &disk->status_sg;
	mutex_lock(&disk->read_lock);
	while (done < bytes) {
		size_t submitted = 0;
		unsigned int count = 0;
		unsigned long flags;
		sg_init_table(disk->data_sg, MOS_STRATA_SEGMENTS);
		while (done + submitted < bytes && count < MOS_STRATA_SEGMENTS) {
			void *address = (char *)destination + done + submitted;
			unsigned int offset = offset_in_page(address);
			unsigned int n = min_t(size_t, PAGE_SIZE - offset, bytes - done - submitted);
			struct page *page = is_vmalloc_addr(address) ? vmalloc_to_page(address) : virt_to_page(address);
			if (!page) { ret = -EFAULT; goto out; }
			sg_set_page(&disk->data_sg[count++], page, n, offset);
			submitted += n;
		}
		sg_mark_end(&disk->data_sg[count-1]);
		disk->header.type = cpu_to_virtio32(disk->device, VIRTIO_BLK_T_IN);
		disk->header.ioprio = 0;
		disk->header.sector = cpu_to_virtio64(disk->device, sector + (done >> 9));
		disk->status = VIRTIO_BLK_S_IOERR;
		sg_init_one(&disk->head_sg, &disk->header, sizeof(disk->header));
		sg_init_one(&disk->status_sg, &disk->status, sizeof(disk->status));
		reinit_completion(&disk->done);
		spin_lock_irqsave(&disk->queue_lock, flags);
		ret = disk->dead ? -ENODEV : virtqueue_add_sgs(disk->queue, lists, 1, 2, disk, GFP_ATOMIC);
		if (!ret)
			virtqueue_kick(disk->queue);
		spin_unlock_irqrestore(&disk->queue_lock, flags);
		if (ret)
			break;
		/* An accepted destination stays owned until completion or device reset.
		 * No timeout recycles pages while DMA may still be in flight. */
		wait_for_completion(&disk->done);
		if (disk->status != VIRTIO_BLK_S_OK) { ret = -EIO; break; }
		done += submitted;
	}
out:
	mutex_unlock(&disk->read_lock);
	return ret;
}

void mos_strata_disk_close(struct mos_strata_disk *disk)
{
	if (disk)
		kref_put(&disk->references, mos_strata_disk_release);
}

static int mos_strata_block_probe(struct virtio_device *device)
{
	struct mos_strata_disk *disk = kzalloc(sizeof(*disk), GFP_KERNEL);
	if (!disk)
		return -ENOMEM;
	disk->device = device;
	device->priv = disk;
	mutex_init(&disk->read_lock);
	spin_lock_init(&disk->queue_lock);
	init_completion(&disk->done);
	kref_init(&disk->references);
	get_device(&device->dev);
	disk->queue = virtio_find_single_vq(device, mos_strata_disk_done, "strata/read");
	if (IS_ERR(disk->queue)) {
		int ret = PTR_ERR(disk->queue);
		kref_put(&disk->references, mos_strata_disk_release);
		return ret;
	}
	virtio_cread(device, struct virtio_blk_config, capacity, &disk->capacity);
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
	pr_info("STRATA_BLOCK ready sectors=%llu transport=virtio-blk page_cache=none\n", disk->capacity);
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
	while (virtqueue_detach_unused_buf(disk->queue)) {
		disk->status = VIRTIO_BLK_S_IOERR;
		complete(&disk->done);
	}
	spin_unlock_irqrestore(&disk->queue_lock, flags);
	device->config->del_vqs(device);
	kref_put(&disk->references, mos_strata_disk_release);
}

static const struct virtio_device_id mos_strata_block_ids[] = {
	{ VIRTIO_ID_BLOCK, VIRTIO_DEV_ANY_ID }, { 0 },
};
static unsigned int mos_strata_block_features[] = { VIRTIO_BLK_F_RO };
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
static bool probe_only;
module_param(probe_sector, ullong, 0400);
module_param(probe_crc, uint, 0400);
module_param(probe_only, bool, 0400);
static int mos_strata_storage_probe(void *unused)
{
	struct mos_strata_disk *disk = NULL;
	void *buffer = (void *)__get_free_page(GFP_KERNEL);
	unsigned short cs;
	u32 crc = 0;
	int ret = -ENODEV, attempt;
	if (!buffer)
		return -ENOMEM;
	for (attempt = 0; attempt < 300 && ret; attempt++) {
		ret = mos_strata_disk_open("vda", &disk);
		if (ret) msleep(10);
	}
	if (!ret) {
		ret = mos_strata_disk_read(disk, probe_sector, buffer, PAGE_SIZE);
		if (!ret) {
			crc = crc32_le(~0U, buffer, PAGE_SIZE) ^ ~0U;
			if (crc != probe_crc) ret = -EILSEQ;
		}
	}
	asm volatile("mov %%cs,%0" : "=r"(cs));
	pr_info("STRATA_STORAGE result=%d cpl=%u mm=%s cpu=%u sector=%llu bytes=%lu crc=%08x expected=%08x\n",
		ret, cs & 3, current->mm ? "present" : "none", raw_smp_processor_id(),
		probe_sector, PAGE_SIZE, crc, probe_crc);
	mos_strata_disk_close(disk);
	free_page((unsigned long)buffer);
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
