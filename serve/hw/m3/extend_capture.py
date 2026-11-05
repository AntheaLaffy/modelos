#!/usr/bin/env python3
"""Capture actual queue pages: header length can exclude allocation inputs."""
from pathlib import Path
def extend(linux,nv):
 p=nv/'src/nvidia/src/kernel/gpu/gsp/message_queue_cpu.c';s=p.read_text()
 marker='/* M3 actual transport pages, including implicit allocation parameters. */'
 if marker not in s:
  anchor='    for (i = 0; i < nElements; i++)\n    {\n        NvU32 timeoutFlags = 0;';assert s.count(anchor)==1
  s=s.replace(anchor,'    '+marker+'\n    l2_record(16, nvdmType, pCQE, nElements * pMQI->queueElementSizeMin);\n\n'+anchor);p.write_text(s)
 p=nv/'kernel-open/nvidia/os-pci.c';s=p.read_text()
 if 'M3 PCI config capture'not in s:
  s='''/* M3 PCI config capture, serialized with the MMIO recorder. */
extern void l2_record(unsigned, unsigned long long, const void *, unsigned);
extern unsigned long l2_mmio_enter(void);
extern void l2_mmio_exit(unsigned long);
'''+s
  for name,width in [('byte',1),('word',2),('dword',4)]:
   anchor=f'    pci_write_config_{name}( (struct pci_dev *) handle, offset, value);';assert s.count(anchor)==1
   s=s.replace(anchor,'''    {
        struct pci_dev *pdev = handle;
        unsigned long irqflags = l2_mmio_enter();
'''+anchor+f'''
        if (pdev->vendor == 0x10de && pdev->device == 0x2b85) {{
            NvU64 meta[3] = {{((NvU64)pci_domain_nr(pdev->bus) << 32) |
                ((NvU64)pdev->bus->number << 8) | pdev->devfn, {width}, value}};
            l2_record(17, offset, meta, sizeof(meta));
        }}
        l2_mmio_exit(irqflags);
    }}''')
  p.write_text(s)
 p=linux/'init/modelos_l1/replay.c';s=p.read_text()
 if 'M3 direct-submit resources'not in s:
  s='#include <linux/vmalloc.h>\n'+s
  anchor='static NV_STATUS l1_execute(struct l1_context *c,struct l1_memory *local,struct l1_memory *host)';assert s.count(anchor)==1
  helper='''/* M3 direct-submit resources: CPU BAR mappings and host DMA pages. */
static u64 m3_cpu_physical(void *p)
{
 return is_vmalloc_addr(p) ? ((u64)vmalloc_to_pfn(p) << PAGE_SHIFT) | offset_in_page(p) : virt_to_phys(p);
}
'''
  s=s.replace(anchor,helper+anchor)
  anchor=' l2_record(11,0,"ready-to-submit",15);';assert s.count(anchor)==1
  s=s.replace(anchor,''' u64 m3_resources[24]={local->gpu,local->bytes,m3_cpu_physical(local->cpu),
     host->gpu,host->bytes,m3_cpu_physical(host->cpu),m3_cpu_physical(c->doorbell),c->token};
 for(unsigned m3_page=0;m3_page<16;m3_page++)m3_resources[8+m3_page]=m3_cpu_physical((char *)host->cpu+m3_page*4096);
 l2_record(18,0,m3_resources,sizeof(m3_resources));
'''+anchor)
  p.write_text(s)
 # Also repair an already prepared private tree from the earlier helper.
 s=p.read_text();s=s.replace('static u64 m3_cpu_physical(const void *p)','static u64 m3_cpu_physical(void *p)');p.write_text(s)
if __name__=='__main__':extend(Path('/workspaces/hw/m3/linux'),Path('/workspaces/hw/m3/driver'))
