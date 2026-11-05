#!/usr/bin/env python3
"""Capture actual queue pages: header length can exclude allocation inputs."""
from pathlib import Path
def extend(linux,nv):
 p=nv/'src/nvidia/arch/nvalloc/unix/include/nv-priv.h';s=p.read_text()
 if 'M3 MMIO physical base'not in s:
  s='/* M3 MMIO physical base audit. */\nextern void modelos_m3_mmio_map(void *);\n'+s
  anchor='unsigned long l2f=l2_mmio_enter();';assert s.count(anchor)==6
  s=s.replace(anchor,anchor+' modelos_m3_mmio_map((void *)(b));');p.write_text(s)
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
 p=nv/'src/nvidia/src/kernel/gpu/gsp/message_queue_cpu.c';s=p.read_text()
 if 'M3 GR input boundary'not in s:
  s='extern void modelos_m3_snapshot_inputs(void);\n'+s
  anchor='    l2_record(16, nvdmType, pCQE, nElements * pMQI->queueElementSizeMin);';assert s.count(anchor)==1
  s=s.replace(anchor,'''    /* M3 GR input boundary: before firmware consumes new channel contexts. */
    if (nvdmType == NVDM_TYPE_RM_RPC) {
        const NvU32 *m3_rpc = gspMsgQueueGetRpcMessageHeader(pMQI, pCQE);
        if (m3_rpc[3] == 0x67 && (m3_rpc[11] == 0xce97 || m3_rpc[11] == 0x902d || m3_rpc[11] == 0xcec0))
            modelos_m3_snapshot_inputs();
    }
'''+anchor);p.write_text(s)
 if 'M3 first-consumer DMA inputs'not in s:
  s='extern void modelos_m3_snapshot_new_inputs(void);\n'+s
  anchor='    /* M3 GR input boundary: before firmware consumes new channel contexts. */';assert s.count(anchor)==1
  s=s.replace(anchor,'    /* M3 first-consumer DMA inputs, before every staged message. */\n    modelos_m3_snapshot_new_inputs();\n'+anchor)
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
 p=nv/'src/nvidia/src/kernel/gpu/mem_mgr/mem_desc.c';s=p.read_text()
 if 'M3 framebuffer CPU mapping'not in s:
  s='''/* M3 framebuffer CPU mapping, no GPU-produced data snapshots. */
extern void modelos_m3_fb_map(void *, unsigned long long);
extern void modelos_m3_fb_unmap(void *);
'''+s
  anchor='    if (Kernel && pMemDesc->_addressSpace == ADDR_SYSMEM) {';assert s.count(anchor)==1
  s=s.replace(anchor,'    if (Kernel && *pAddress && pMemDesc->_addressSpace == ADDR_FBMEM) modelos_m3_fb_map((void *)*pAddress, Size);\n'+anchor)
  anchor='    if (Kernel && Address && pMemDesc->_addressSpace == ADDR_SYSMEM) l2_unmap((void *)Address);';assert s.count(anchor)==1
  s=s.replace(anchor,anchor+'\n    if (Kernel && Address && pMemDesc->_addressSpace == ADDR_FBMEM) modelos_m3_fb_unmap((void *)Address);')
  p.write_text(s)
 p=nv/'src/nvidia/generated/g_gpu_access_nvoc.h';s=p.read_text()
 if 'M3 mapped CPU stores'not in s:
  s='/* M3 mapped CPU stores, including persistent RAMFC/PTE mappings. */\nextern void modelos_m3_cpu_write(void *, unsigned long long);\n'+s
  import re
  for suffix,ty in [('08','NvU8'),('16','NvU16'),('32','NvU32'),('64','NvU64')]:
   pattern=r'^#define MEM_WR'+suffix+r'\(a, d\).*$'
   replacement=f'#define MEM_WR{suffix}(a, d) do {{ volatile {ty} *_m3_p = (volatile {ty} *)(a); *_m3_p = (d); modelos_m3_cpu_write((void *)_m3_p, sizeof(*_m3_p)); }} while (0)'
   s,count=re.subn(pattern,replacement,s,flags=re.M);assert count==1
  p.write_text(s)
 p=nv/'src/nvidia/src/libraries/nvport/memory/memory_unix_kernel_os.c';s=p.read_text()
 if 'M3 mapped memory copies'not in s:
  s='/* M3 mapped memory copies: observe actual CPU writes, not GPU diffs. */\nextern void modelos_m3_cpu_write(void *, unsigned long long);\n'+s
  anchor='    return os_mem_copy(pDestination, pSource, srcSize);';assert s.count(anchor)==1
  s=s.replace(anchor,'    void *result = os_mem_copy(pDestination, pSource, srcSize);\n    modelos_m3_cpu_write(pDestination, srcSize);\n    return result;')
  anchor='    return os_mem_set(pData, value, lengthBytes);';assert s.count(anchor)==1
  s=s.replace(anchor,'    void *result = os_mem_set(pData, value, lengthBytes);\n    modelos_m3_cpu_write(pData, lengthBytes);\n    return result;')
  p.write_text(s)
 p=nv/'src/nvidia/generated/g_gpu_access_nvoc.h';s=p.read_text()
 if 'M3 direct MMIO scalars'not in s:
  import re
  s='''/* M3 direct MMIO scalars: include pointer-based register access. */
extern void modelos_m3_cpu_scalar(void *, unsigned long long, unsigned);
extern void modelos_m3_cpu_read_value(void *, unsigned long long, unsigned);
'''+s
  for suffix,ty in [('08','NvU8'),('16','NvU16'),('32','NvU32'),('64','NvU64')]:
   wr=f'#define MEM_WR{suffix}(a, d) do {{ volatile {ty} *_m3_p = (volatile {ty} *)(a); {ty} _m3_v = (d); *_m3_p = _m3_v; modelos_m3_cpu_scalar((void *)_m3_p, _m3_v, sizeof(_m3_v)); }} while (0)'
   s,count=re.subn(r'^#define MEM_WR'+suffix+r'\(a, d\).*$',wr,s,flags=re.M);assert count==1
   rd=f'#define MEM_RD{suffix}(a) ({{ const volatile {ty} *_m3_p = (const volatile {ty} *)(a); {ty} _m3_v = *_m3_p; modelos_m3_cpu_read_value((void *)_m3_p, _m3_v, sizeof(_m3_v)); _m3_v; }})'
   s,count=re.subn(r'^#define MEM_RD'+suffix+r'\(a\).*$',rd,s,flags=re.M);assert count==1
  p.write_text(s)
 p=nv/'src/nvidia/src/kernel/gpu/mem_mgr/mem_utils.c';s=p.read_text()
 if 'M3 physical surface writes'not in s:
  anchor='NV_STATUS\nmemmgrMemWrite_IMPL\n';assert s.count(anchor)==1
  helper='''/* M3 physical surface writes: record CPU inputs, not a VRAM snapshot. */
extern void l2_record(unsigned, unsigned long long, const void *, unsigned);
void modelos_m3_surface_write(void *descriptor, unsigned long long offset,
                              const void *data, unsigned long long bytes)
{
    MEMORY_DESCRIPTOR *desc = descriptor;
    if (memdescGetAddressSpace(desc) != ADDR_FBMEM) return;
    for (NvU64 off = 0; off < bytes;) {
        NvU64 count = NV_MIN(bytes - off, 4096 - ((offset + off) & 4095));
        l2_record(34, memdescGetPhysAddr(desc, AT_GPU, offset + off),
                  (const NvU8 *)data + off, (unsigned)count);
        off += count;
    }
}
'''
  s=s.replace(anchor,helper+anchor)
  anchor='''    if (status == NV_OK)
        return NV_OK;

    return memmgrMemReadOrWriteInBlocks(pMemoryManager, pDstInfo, pBuf,''';assert s.count(anchor)==1
  s=s.replace(anchor,'''    if (status == NV_OK) {
        modelos_m3_surface_write(pDstInfo->pMemDesc, pDstInfo->offset, pBuf, size);
        return NV_OK;
    }

    return memmgrMemReadOrWriteInBlocks(pMemoryManager, pDstInfo, pBuf,''')
  p.write_text(s)
 p=nv/'src/nvidia/src/kernel/gpu/mmu/gmmu_walk.c';s=p.read_text()
 if 'M3 page-table fill inputs'not in s:
  s='''/* M3 page-table fill inputs, before closing their CPU transfer. */
extern void modelos_m3_surface_write(void *, unsigned long long, const void *, unsigned long long);
'''+s
  anchor='''        memmgrMemEndTransfer(pMemoryManager, &dest, sizeOfEntries,
                             transferFlags);''';assert s.count(anchor)==1
  s=s.replace(anchor,'''        modelos_m3_surface_write(pMemDesc[j], dest.offset, pEntries, sizeOfEntries);
'''+anchor);p.write_text(s)
 p=nv/'src/nvidia/src/kernel/gpu/mem_mgr/arch/maxwell/virt_mem_allocator_gm107.c';s=p.read_text()
 if 'M3 leaf PTE mapping inputs'not in s:
  s='''/* M3 leaf PTE mapping inputs, distinct from directory fills. */
extern void modelos_m3_surface_write(void *, unsigned long long, const void *, unsigned long long);
'''+s
  anchor='''    memmgrMemEndTransfer(pMemoryManager, &surf, sizeOfEntries, transferFlags);''';assert s.count(anchor)==1
  s=s.replace(anchor,'''    modelos_m3_surface_write(pMemDesc, surf.offset, pIter->pMap, sizeOfEntries);
'''+anchor);p.write_text(s)
 p=nv/'src/nvidia/src/kernel/gpu/mem_mgr/mem_utils.c';s=p.read_text()
 if 'M3 explicit SYS page-table inputs'not in s:
  s+='''
/* M3 explicit SYS page-table inputs; generic SYS transfers are not snapshots. */
void modelos_m3_page_table_write(void *descriptor, unsigned long long offset,
                                 const void *data, unsigned long long bytes)
{
    MEMORY_DESCRIPTOR *desc = descriptor;
    if (memdescGetAddressSpace(desc) == ADDR_FBMEM) {
        modelos_m3_surface_write(descriptor, offset, data, bytes);
        return;
    }
    if (memdescGetAddressSpace(desc) != ADDR_SYSMEM) return;
    for (NvU64 off = 0; off < bytes;) {
        NvU64 count = NV_MIN(bytes - off, 4096 - ((offset + off) & 4095));
        l2_record(37, memdescGetPhysAddr(desc, AT_GPU, offset + off),
                  (const NvU8 *)data + off, (unsigned)count);
        off += count;
    }
}
'''
 p.write_text(s)
 from pte_capture import extend as extend_pt
 extend_pt(nv)
if __name__=='__main__':extend(Path('/workspaces/hw/m3/linux'),Path('/workspaces/hw/m3/driver'))
