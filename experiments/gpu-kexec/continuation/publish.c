// SPDX-License-Identifier: GPL-2.0
#include <linux/module.h>
#include <linux/mm.h>
#include <linux/memblock.h>
#include <linux/kexec_handover.h>
#include <linux/firmware.h>
#include <linux/pci.h>
#include <linux/syscore_ops.h>
#include <linux/delay.h>
#include <linux/ktime.h>
#include "handoff.h"
#include "snapshot.h"
#include "cases.h"
#include "request.h"
static struct dps_handoff *h;
static struct pci_dev *gpu;
static void probe(const char *stage)
{
 volatile u32 *q=phys_to_virt(h->queue_phys);u64 deadline;bool bad=false;u16 command;
 pci_read_config_word(gpu,PCI_COMMAND,&command);
 if(!(command&PCI_COMMAND_MASTER)){h->probe_status=2;goto out;}
 WRITE_ONCE(q[6],1);wmb();WRITE_ONCE(q[0],h->serial+1);wmb();deadline=ktime_get_ns()+5000000000ULL;
 while(READ_ONCE(q[1])!=h->serial+1&&ktime_get_ns()<deadline)udelay(10);
 rmb();bad=q[1]!=h->serial+1||q[5];
 bad|=READ_ONCE(q[17])!=h->serial+1;
 h->probe_status=bad?2:1;if(!bad)h->serial++;
out:h->checksum=dps_checksum(h);wmb();
 pr_notice("KEXEC_DPS_%s_PROBE status=%u command=%u ack=%u pci=%04x\n",stage,h->probe_status,q[0],q[1],command);
}
static void before_jump(void *unused){probe("PREJUMP");}
static const struct syscore_ops probe_ops={.shutdown=before_jump};
static struct syscore probe_core={.ops=&probe_ops};
static int __init publish(void)
{
 phys_addr_t start,bytes;const struct firmware *f;int ret;volatile u32 *q;struct pci_dev *dev=NULL;
 if(!kho_is_enabled()||!reserve_mem_find_by_name(DPS_NAME,&start,&bytes)||bytes<sizeof(*h))return -ENODEV;
 ret=request_firmware_direct(&f,"dps.bin",NULL);if(ret)return ret;
 if(f->size!=sizeof(struct dps_request_bundle)){release_firmware(f);return -EINVAL;}
 h=phys_to_virt(start);memcpy(h,f->data,sizeof(*h));
 memcpy((void *)h+DPS_REQUEST_OFFSET,&((const struct dps_request_bundle *)f->data)->requests,sizeof(struct dps_request_handoff));release_firmware(f);
 if(memcmp(h->magic,DPS_MAGIC,8)||h->checksum!=dps_checksum(h)||h->serial!=DPS_REQUEST_SOURCE_SERIAL||(h->queue_phys&4095)||!pfn_valid(h->queue_phys>>PAGE_SHIFT))return -EINVAL;
 q=phys_to_virt(h->queue_phys);if(q[0]!=DPS_REQUEST_SOURCE_SERIAL||q[1]!=DPS_REQUEST_SOURCE_SERIAL||q[5])return -EINVAL;
 {
  phys_addr_t free_start,free_bytes;
  struct kexec_free_snapshot *snapshot;
  if(!reserve_mem_find_by_name(KEXEC_FREE_NAME,&free_start,&free_bytes)||free_bytes<sizeof(*snapshot))return -EINVAL;
  snapshot=phys_to_virt(free_start);
  WRITE_ONCE(snapshot->protected_phys,h->queue_phys);wmb();
 }

 while((dev=pci_get_device(PCI_VENDOR_ID_NVIDIA,PCI_ANY_ID,dev))){
  u16 flags;int off;if((dev->class>>16)!=PCI_BASE_CLASS_DISPLAY)continue;
  gpu=pci_dev_get(dev);
  off=pci_find_capability(dev,PCI_CAP_ID_MSI);if(off){pci_read_config_word(dev,off+PCI_MSI_FLAGS,&flags);pci_write_config_word(dev,off+PCI_MSI_FLAGS,flags&~PCI_MSI_FLAGS_ENABLE);}
  off=pci_find_capability(dev,PCI_CAP_ID_MSIX);if(off){pci_read_config_word(dev,off+PCI_MSIX_FLAGS,&flags);pci_write_config_word(dev,off+PCI_MSIX_FLAGS,(flags|PCI_MSIX_FLAGS_MASKALL)&~PCI_MSIX_FLAGS_ENABLE);}
 }
 if(!gpu)return -ENODEV;
 probe("SOURCE");
 if(h->probe_status!=1)return -ETIMEDOUT;
 register_syscore(&probe_core);pr_info("KEXEC_DPS_PUBLISHED queue=%llx copy=%u serial=%u\n",h->queue_phys,h->copy_mode,h->serial);return 0;
}
static void __exit unload(void){unregister_syscore(&probe_core);pci_dev_put(gpu);}
module_init(publish);module_exit(unload);MODULE_LICENSE("GPL");
