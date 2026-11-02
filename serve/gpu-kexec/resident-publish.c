// SPDX-License-Identifier: GPL-2.0
/* Guest-only, deliberately keeps allocations alive until the VM exits. */
#include <linux/module.h>
#include <linux/mm.h>
#include <linux/memblock.h>
#include <linux/kexec_handover.h>
#include <linux/firmware.h>
#include <linux/pci.h>
#include <linux/syscore_ops.h>
#include <linux/delay.h>
#include <linux/ktime.h>
#include "resident.h"
static bool gpu, corrupt, probe;
module_param(probe,bool,0400);
module_param(gpu,bool,0400);module_param(corrupt,bool,0400);
static struct page *pages[LIVE_SAMPLES];
static struct live_handoff h;
static struct live_handoff *handoff;
static struct pci_dev *live_dev;
static void gpu_probe(const char *stage)
{
 volatile u32 *q=phys_to_virt(handoff->queue_phys);u16 command;u64 deadline;
 pci_read_config_word(live_dev,PCI_COMMAND,&command);
 pr_notice("KEXEC_LIVE_%s_PCI before=%04x ",stage,command);
 pci_set_master(live_dev);pci_read_config_word(live_dev,PCI_COMMAND,&command);
 pr_cont("after=%04x\n",command);
 /* Repeat the last step at the same KV position. Numerical state is
  * unchanged, but a new sequence proves work after device_shutdown(). */
 wmb();WRITE_ONCE(q[0],handoff->serial+1);wmb();
 deadline=ktime_get_ns()+5000000000ULL;
 while(READ_ONCE(q[1])!=handoff->serial+1&&ktime_get_ns()<deadline)udelay(50);
 rmb();
 handoff->reserved=(q[1]==handoff->serial+1&&q[4]==handoff->next_token&&!q[5])?1:2;
 if(handoff->reserved==1)handoff->serial++;
 for(unsigned i=0;i<6;i++)handoff->queue[i]=q[i];
 handoff->checksum=live_checksum(handoff);wmb();
 pr_notice("KEXEC_LIVE_%s_PROBE status=%u command=%u ack=%u token=%u expected=%u error=%u\n",stage,handoff->reserved,q[0],q[1],q[4],handoff->next_token,q[5]);
}
static void before_jump(void *unused){gpu_probe("PREJUMP");}
static const struct syscore_ops probe_ops={.shutdown=before_jump};
static struct syscore probe_core={.ops=&probe_ops};

static int __init publish(void)
{
 phys_addr_t start,bytes;const struct firmware *f;struct pci_dev *dev=NULL;int ret;
 if(!kho_is_enabled()||!reserve_mem_find_by_name(LIVE_NAME,&start,&bytes)||bytes<sizeof(h))return -ENODEV;
 if(gpu){
  ret=request_firmware_direct(&f,"resident.bin",NULL);if(ret)return ret;
  if(f->size!=sizeof(h)){release_firmware(f);return -EINVAL;}
  memcpy(&h,f->data,sizeof(h));release_firmware(f);
  if(memcmp(h.magic,LIVE_MAGIC,8)||h.checksum!=live_checksum(&h)||h.mode!=1||h.serial!=h.queue[0]||h.serial!=h.queue[1])return -EINVAL;
  if((h.queue_phys&4095)||!pfn_valid(h.queue_phys>>PAGE_SHIFT)||memcmp(phys_to_virt(h.queue_phys),h.queue,sizeof(h.queue)))return -EINVAL;
 }else{memcpy(h.magic,LIVE_MAGIC,8);h.version=1;h.bytes=sizeof(h);h.generation=1;}
 for(unsigned i=0;i<LIVE_SAMPLES;i++){
  unsigned char *p;
  pages[i]=alloc_page(GFP_KERNEL);if(!pages[i])return -ENOMEM;
  p=page_address(pages[i]);for(unsigned j=0;j<PAGE_SIZE;j++)p[j]=(i*17+j*13+7)&255;
  h.page[i].phys=page_to_phys(pages[i]);h.page[i].fnv=live_fnv(p,PAGE_SIZE);h.samples++;
 }
 if(gpu)while((dev=pci_get_device(PCI_VENDOR_ID_NVIDIA,PCI_ANY_ID,dev))){
  u16 control;int off;
  if((dev->class>>16)!=PCI_BASE_CLASS_DISPLAY)continue;
  off=pci_find_capability(dev,PCI_CAP_ID_MSI);
  if(off){pci_read_config_word(dev,off+PCI_MSI_FLAGS,&control);pci_write_config_word(dev,off+PCI_MSI_FLAGS,control&~PCI_MSI_FLAGS_ENABLE);}
  off=pci_find_capability(dev,PCI_CAP_ID_MSIX);
  if(off){pci_read_config_word(dev,off+PCI_MSIX_FLAGS,&control);pci_write_config_word(dev,off+PCI_MSIX_FLAGS,(control|PCI_MSIX_FLAGS_MASKALL)&~PCI_MSIX_FLAGS_ENABLE);}
  pr_info("KEXEC_LIVE_IRQ_MASKED pci=%s\n",pci_name(dev));
  if(probe&&!live_dev)live_dev=pci_dev_get(dev);
 }
 h.checksum=live_checksum(&h);
 handoff=phys_to_virt(start);memcpy(handoff,&h,sizeof(h));wmb();
 if(probe){
  if(!gpu||!live_dev)return -EINVAL;
  gpu_probe("SOURCE");
  if(handoff->reserved!=1){pr_err("KEXEC_LIVE_SOURCE_PROBE_FAIL\n");return -ETIMEDOUT;}
  register_syscore(&probe_core);
 }
 if(corrupt)((unsigned char *)phys_to_virt(h.page[0].phys))[0]^=1;
 pr_info("KEXEC_LIVE_PUBLISHED mode=%u phys=%pa samples=%u queue=%llx serial=%u corrupt=%u no_kho_preserve_pages=1\n",h.mode,&start,h.samples,h.queue_phys,h.serial,corrupt);
 return 0;
}
static void __exit unload(void){if(probe){unregister_syscore(&probe_core);pci_dev_put(live_dev);}for(unsigned i=0;i<LIVE_SAMPLES;i++)if(pages[i])__free_page(pages[i]);}
module_init(publish);module_exit(unload);MODULE_LICENSE("GPL");
MODULE_DESCRIPTION("Publish live GPU queue GPA and unregistered DMA-lifetime canaries");
