#ifdef CONFIG_MODELOS_ROLE_BOOT
// SPDX-License-Identifier: MIT
/* Fixed-memory, single-owner legacy virtio-blk queue for Linux role boot.
 * Virtio request/ring ABI is the same as the generic backend below. No PCI
 * driver core, DMA allocator, IRQ callback, completion or task is required.
 * The CPU guest explicitly requests the transitional virtio PCI transport. */
#include <linux/types.h>
#include <linux/string.h>
#include "strata-storage.h"
#include "role.h"
#include "block-ring.h"
#define ROLE_VQ_MAX 1024
#define ROLE_BLK_F_SIZE_MAX (1U << 1)
#define ROLE_BLK_F_RO (1U << 5)
#define ROLE_BLK_F_FLUSH (1U << 9)
#define ROLE_BLK_READ_MAX (1U << 20)
struct role_desc {u64 address;u32 bytes;u16 flags,next;};
struct role_used {u32 id,bytes;};
struct role_queue;
struct mos_strata_disk {
 u16 io,size,available,completed;
 u64 capacity,read_bytes,read_requests;
 bool open,nvme,cache;
 u32 read_limit,active,peak;
 struct role_queue *queue;
};
/* Device-local queues let an immutable Expert source and an explicitly
 * writable cache coexist. Only opened devices allocate DMA metadata/staging;
 * every allocation belongs to the same role ObjectMemory and reset fence. */
static struct mos_strata_disk role_virtio[8],role_boot;
static bool role_disk_known(const struct mos_strata_disk *d){
 if(d==&role_boot)return true;
 for(unsigned i=0;i<8;i++)if(d==&role_virtio[i])return true;
 return false;
}
static bool role_disk_open(const struct mos_strata_disk *d){return role_disk_known(d)&&d->open;}
enum { ROLE_OBJECT_STAGING = 65536 };
struct role_queue {
 u8 ring[36864] __attribute__((aligned(4096)));
 struct {u32 type,priority;u64 sector;} request[ROLE_VQ_MAX/3] __attribute__((aligned(16)));
 volatile u8 status[ROLE_VQ_MAX/3];
 struct role_block_request reads[ROLE_VQ_MAX/3];
 u64 bounce;
 struct {u64 destination;u32 bytes,shift;} copy[ROLE_VQ_MAX/3];
};
static inline u16 blk_inw(u16 port){u16 v;asm volatile("inw %1,%0":"=a"(v):"Nd"(port));return v;}
static inline u32 blk_inl(u16 port){u32 v;asm volatile("inl %1,%0":"=a"(v):"Nd"(port));return v;}
static inline void blk_outw(u16 port,u16 v){asm volatile("outw %0,%1"::"a"(v),"Nd"(port));}
static inline void blk_outl(u16 port,u32 v){asm volatile("outl %0,%1"::"a"(v),"Nd"(port));}
static u32 blk_pci_read(u32 bdf,unsigned offset){blk_outl(0xcf8,0x80000000U|(bdf<<8)|offset);return blk_inl(0xcfc);}
static void blk_pci_write(u32 bdf,unsigned offset,u32 value){blk_outl(0xcf8,0x80000000U|(bdf<<8)|offset);blk_outl(0xcfc,value);}
#include "strata-nvme.c"
static int blk_reset(struct mos_strata_disk *disk)
{
 if(disk->nvme){int rc=role_nvme_reset();if(!rc){disk->open=false;disk->active=0;}return rc;}
 u64 deadline=role_tsc()+role_tsc_hz;
 role_out(disk->io+18,0);
 while(role_in(disk->io+18)){if(role_tsc()>deadline)return -5;role_pause();}
 disk->open=false;disk->active=0;
 if(disk->queue){
  struct role_queue *q=disk->queue;
  if(q->bounce&&mos_role_dma_free(q->bounce))role_runtime_fault();
  if(mos_role_dma_free(role_pa(q)))role_runtime_fault();
  disk->queue=NULL;
 }
 return 0;
}
static int blk_open_boot(struct mos_strata_disk **result)
{
 if(role_boot.open)return -16;
 memset(&role_boot,0,sizeof(role_boot));
 int rc=role_nvme_open(&role_boot);
 if(rc){if(role_nvme_reset())role_halt();memset(&role_boot,0,sizeof(role_boot));return rc;}
 *result=&role_boot;return 0;
}
int mos_strata_disk_open(const char *name,struct mos_strata_disk **result)
{
 unsigned bdf,ordinal=0;u32 bar=0;
 if(!name||!result)return -22;
 bool cache=!strncmp(name,"cache-",6);
 if(cache)name+=6;
 bool strict=cache||!strncmp(name,"model-",6);
 if(strict&&!cache)name+=6;
 bool boot=!strcmp(name,"boot");
 if(strict&&boot)return -22;
 if(!boot&&(strlen(name)!=3||name[0]!='v'||name[1]!='d'||name[2]<'a'||name[2]>'h'))return -22;
 /* A separate boot-device adapter never substitutes for the timing device.
  * Each device opens once; the two can be open together. */
 if(boot)return blk_open_boot(result);
 struct mos_strata_disk *d=&role_virtio[name[2]-'a'];
 if(d->open)return -16;
 for(bdf=0;bdf<65536;bdf++){
  if(blk_pci_read(bdf,0)==0x10011af4){
   if(ordinal++!=(unsigned)(name[2]-'a'))continue;
   bar=blk_pci_read(bdf,16);
   if(!(bar&1)||(bar&~3U)>65500)return -19;
   blk_pci_write(bdf,4,(blk_pci_read(bdf,4)&0xffff)|5);break;
  }
 }
 if(!bar)return !strict&&!strcmp(name,"vda")?blk_open_boot(result):-19;
 memset(d,0,sizeof(*d));d->io=bar&~3U;
 if(blk_reset(d))return -5;
 role_out(d->io+18,1);role_out(d->io+18,3);
 /* No indirect descriptors, event-index suppression, MSI-X or IRQs. */
 u32 offered=blk_inl(d->io);
 if(cache&&(offered&ROLE_BLK_F_RO)){blk_reset(d);return -30;}
 if(cache&&!(offered&ROLE_BLK_F_FLUSH)){blk_reset(d);return -95;}
 u32 negotiated=offered&(ROLE_BLK_F_SIZE_MAX|ROLE_BLK_F_RO|ROLE_BLK_F_FLUSH);
 d->cache=cache;
 d->read_limit=ROLE_BLK_READ_MAX;
 if(negotiated&ROLE_BLK_F_SIZE_MAX){
  /* Legacy config begins at20 without MSI-X; size_max follows capacity.
   * Zero means no device limit. One contiguous data descriptor is used. */
  u32 maximum=blk_inl(d->io+28);
  if(maximum&&maximum<d->read_limit)d->read_limit=maximum&~511U;
  if(!d->read_limit){blk_reset(d);return -22;}
 }
 blk_outl(d->io+4,negotiated);blk_outw(d->io+14,0);
 d->size=blk_inw(d->io+12);
 if(d->size<3||d->size>ROLE_VQ_MAX){blk_reset(d);return -22;}
 u64 queue=mos_role_dma_alloc(sizeof(struct role_queue),4096);
 if(!queue){blk_reset(d);return -12;}
 d->queue=role_va(queue);memset(d->queue,0,sizeof(*d->queue));
 d->queue->bounce=mos_role_dma_alloc((u64)(d->size/3)*ROLE_OBJECT_STAGING,4096);
 if(!d->queue->bounce){blk_reset(d);return -12;}
 /* avail.flags=NO_INTERRUPT; used completions are consumed by this owner. */
 *(u16 *)(d->queue->ring+d->size*16)=1;
 blk_outl(d->io+8,role_pa(d->queue->ring)>>12);
 d->capacity=(u64)blk_inl(d->io+20)|((u64)blk_inl(d->io+24)<<32);
 role_out(d->io+18,7);d->open=true;*result=d;
 role_puts("STRATA_BLOCK polled static-ring sectors=");role_hex(d->capacity);role_puts(" queue=");role_hex(d->size);role_puts(" max_read=");role_hex(d->read_limit);role_puts("\n");return 0;
}
u64 mos_strata_disk_bytes(struct mos_strata_disk *d)
{
 return role_disk_open(d)&&d->capacity<=~0UL/512?d->capacity*512:0;
}
u32 mos_strata_disk_read_limit(struct mos_strata_disk *d)
{
 return role_disk_open(d)?d->read_limit:0;
}
/* The transport owns its alignment geometry. NVMe's per-request bounce
 * accepts byte ranges up to MDTS; virtio shares its negotiated descriptors
 * and its private byte-read staging capacity. */
u32 mos_strata_object_read_limit(struct mos_strata_disk *d,u64 source,u64 destination,u32 bytes)
{
 if(!role_disk_open(d))return 0;
 if(d->nvme||!((source|destination|bytes)&511))return d->read_limit;
 u32 capacity=d->read_limit;
 if(capacity>ROLE_OBJECT_STAGING)capacity=ROLE_OBJECT_STAGING;
 u32 payload=capacity-(source&511);
 return payload>=512?payload&~511U:payload;
}
/* A single owner fills/polls each hardware queue. Both transports retire
 * independent model-object cookies, including out-of-order completions. */
static int role_disk_post_command(struct mos_strata_disk *d,u64 cookie,u64 sector,
 void *buffer,size_t bytes,u32 type)
{
 if(!role_disk_open(d)||!cookie||(type!=0&&type!=1&&type!=4))return -22;
 if(type&&!d->cache)return -30;
 if(type==4){
  if(bytes||buffer||sector)return -22;
  if(d->active)return -16;
 }else if(!bytes||bytes>d->read_limit||(bytes&511)||!buffer||
    (role_pa(buffer)&511)||sector>d->capacity||(bytes>>9)>d->capacity-sector)return -22;
 if(d->nvme)return type?-30:role_nvme_post(cookie,sector*512,buffer,bytes);
 int slot=role_block_find(d->queue->reads,d->size/3);if(slot<0)return slot;
 int rc=type?role_block_begin_status(d->queue->reads+slot,cookie):role_block_begin(d->queue->reads+slot,cookie,bytes);
 if(rc)return rc;
 struct role_desc *desc=(void *)d->queue->ring;
 volatile u16 *avail=(void *)(d->queue->ring+d->size*16);
 unsigned head=3*slot;
 d->queue->request[slot].type=type;d->queue->request[slot].priority=0;d->queue->request[slot].sector=sector;
 d->queue->status[slot]=255;d->queue->copy[slot].bytes=0;
 desc[head]=(struct role_desc){role_pa(&d->queue->request[slot]),16,1,head+(type==4?2:1)};
 desc[head+1]=type==4?(struct role_desc){0}:
  (struct role_desc){role_pa(buffer),bytes,type==0?3:1,head+2};
 desc[head+2]=(struct role_desc){role_pa((const void *)&d->queue->status[slot]),1,2,0};
 avail[2+(d->available%d->size)]=head;
 d->active++;if(d->peak<d->active)d->peak=d->active;
 asm volatile("sfence":::"memory");avail[1]=++d->available;
 asm volatile("mfence":::"memory");blk_outw(d->io+16,0);return 0;
}
int mos_strata_disk_post(struct mos_strata_disk *d,u64 cookie,u64 sector,void *destination,size_t bytes)
{
 return role_disk_post_command(d,cookie,sector,destination,bytes,0);
}
int mos_strata_object_write_validate(struct mos_strata_disk *d,u64 destination,u64 bytes)
{
 if(!role_disk_open(d))return -22;
 if(!d->cache||d->nvme)return -30;
 if(!bytes||((destination|bytes)&511)||d->capacity>~0UL/512||
    destination>d->capacity*512||bytes>d->capacity*512-destination)return -22;
 return 0;
}
u32 mos_strata_object_write_limit(struct mos_strata_disk *d,u64 source,u64 destination,u32 bytes)
{
 if(mos_strata_object_write_validate(d,destination,bytes)||(source&511))return 0;
 return d->read_limit;
}
int mos_strata_object_write_post(struct mos_strata_disk *d,u64 cookie,u64 source,u64 destination,u32 bytes)
{
 int rc=mos_strata_object_write_validate(d,destination,bytes);if(rc)return rc;
 if(!role_ram_contains(source,bytes))return -22;
 return role_disk_post_command(d,cookie,destination>>9,role_va(source),bytes,1);
}
int mos_strata_object_flush_post(struct mos_strata_disk *d,u64 cookie)
{
 return role_disk_post_command(d,cookie,0,NULL,0,4);
}

int mos_strata_disk_poll(struct mos_strata_disk *d,struct mos_strata_disk_completion *out)
{
 if(!role_disk_open(d)||!out)return -22;
 if(d->nvme)return role_nvme_poll(d,out);
 if(!d->active)return 0;
 volatile u16 *used=(void *)(((u64)(d->queue->ring+d->size*16+6+2*d->size)+4095)&~4095UL);
 u16 next=__atomic_load_n(&used[1],__ATOMIC_ACQUIRE);
 if(next==d->completed)return 0;
 if((u16)(next-d->completed)>d->active)return -5;
 volatile struct role_used *entry=(void *)&used[2+4*(d->completed%d->size)];
 u32 head=entry->id;
 if(head%3||head/3>=(unsigned)d->size/3)return -5;
 unsigned slot=head/3;struct role_block_request *r=d->queue->reads+slot;
 int rc=role_block_complete(r,entry->bytes,d->queue->status[slot]);if(rc<0)return rc;
 out->cookie=r->cookie;out->result=rc?-5:0;
 if(!rc&&d->queue->request[slot].type==0){
  if(d->queue->copy[slot].bytes)memcpy(role_va(d->queue->copy[slot].destination),
   role_va(d->queue->bounce+(u64)slot*ROLE_OBJECT_STAGING+d->queue->copy[slot].shift),d->queue->copy[slot].bytes);
  d->read_bytes+=d->queue->copy[slot].bytes?d->queue->copy[slot].bytes:r->bytes;d->read_requests++;
 }
 d->queue->copy[slot].bytes=0;d->completed++;d->active--;return 1;
}
/* Every byte-read owns private staging through its DMA completion. No
 * sector padding is ever written outside the admitted Object range. */
int mos_strata_object_read_post(struct mos_strata_disk *d,u64 cookie,u64 source,u64 destination,u32 bytes)
{
 if(!role_disk_open(d))return -22;
 if(!cookie||!bytes||d->capacity>~0UL/512||!role_ram_contains(destination,bytes)||source>d->capacity*512||
    bytes>d->capacity*512-source)return -22;
 if(d->nvme)return role_nvme_post(cookie,source,role_va(destination),bytes);
 int slot=role_block_find(d->queue->reads,d->size/3);if(slot<0)return slot;
 u32 shift=source&511;bool copy=shift||(bytes&511)||(destination&511);
 u32 dma_bytes=copy?(shift+bytes+511)&~511U:bytes;
 if(copy&&dma_bytes>ROLE_OBJECT_STAGING)return -22;
 void *staging=role_va(d->queue->bounce+(u64)slot*ROLE_OBJECT_STAGING);
 int ret=mos_strata_disk_post(d,cookie,source>>9,copy?staging:role_va(destination),dma_bytes);
 if(ret)return ret;
 if(copy){d->queue->copy[slot].destination=destination;d->queue->copy[slot].bytes=bytes;d->queue->copy[slot].shift=shift;}
 return 0;
}
int mos_strata_object_read_poll(struct mos_strata_disk *d,struct mos_strata_disk_completion *out)
{
 return mos_strata_disk_poll(d,out);
}
int mos_strata_disk_read(struct mos_strata_disk *d,u64 sector,void *destination,size_t bytes)
{
 if(!role_disk_open(d)||!bytes||(bytes&511)||!destination||
    sector>d->capacity||(bytes>>9)>d->capacity-sector)return -22;
 size_t done=0;
 while(done<bytes){
  unsigned n=bytes-done>d->read_limit?d->read_limit:bytes-done;
  struct mos_strata_disk_completion completion;int ret;
  ret=mos_strata_disk_post(d,1,sector+(done>>9),(u8 *)destination+done,n);if(ret)return ret;
  u64 deadline=role_tsc()+role_tsc_hz*5;
  while(!(ret=mos_strata_disk_poll(d,&completion))){
   if(role_tsc()>deadline){ret=-5;break;}role_pause();
  }
  if(ret<0){
   if(blk_reset(d)){role_puts("STRATA_BLOCK reset unacknowledged; retaining DMA ownership\n");role_halt();}
   return ret;
  }
  if(completion.cookie!=1||completion.result)return -5;
  done+=n;
 }
 return 0;
}
void mos_strata_disk_close(struct mos_strata_disk *d)
{
 if(role_disk_open(d)&&blk_reset(d)){
  role_puts("STRATA_BLOCK close reset unacknowledged; retaining DMA ownership\n");role_halt();
 }
}

void mos_strata_disk_stats(struct mos_strata_disk *d,struct mos_strata_io_stats *s)
{
 memset(s,0,sizeof(*s));if(!role_disk_known(d))return;s->read_bytes=d->read_bytes;s->read_requests=d->read_requests;s->inflight=d->nvme?nvme.active:d->active;s->peak_inflight=d->nvme?nvme.peak:d->peak;
}

#else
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

#endif /* CONFIG_MODELOS_ROLE_BOOT */
