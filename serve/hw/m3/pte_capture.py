#!/usr/bin/env python3
"""Capture CPU inputs in BAR page-table callbacks, including map reuse."""
import re
def extend(nv):
 pre='''/* M3 BAR page-table CPU write inputs. */
extern void modelos_m3_surface_write(void *, unsigned long long, const void *, unsigned long long);
'''
 p=nv/'src/nvidia/src/kernel/gpu/bus/arch/maxwell/kern_bus_gm107.c';s=p.read_text()
 if 'M3 BAR page-table CPU write inputs'not in s:
  begin=s.index('_kbusWalkCBMapNextEntries_RmAperture\n')
  end=s.index('    *pProgress = entryIndexHi - entryIndexLo + 1;',begin)
  body=s[begin:end]
  pattern=r'(_busWalkCBMapNextEntries_UpdatePhysAddr\(pGpu,\s*&entryValue,\s*pIter,\s*pageSize\);)'
  body,count=re.subn(pattern,r'\1\n                modelos_m3_surface_write(pMemDesc, (NvU64)entryIndex * pLevelFmt->entrySize, entryValue.v8, pLevelFmt->entrySize);',body)
  assert count>=4,('BAR PTE callback coverage',count)
  p.write_text(pre+s[:begin]+body+s[end:])
 p=nv/'src/nvidia/src/kernel/gpu/mmu/bar2_walk.c';s=p.read_text()
 if 'M3 BAR page-table CPU write inputs'not in s:
  begin=s.index('_bar2WalkCBFillEntries\n');end=s.index('    *pProgress = entryIndexHi - entryIndexLo + 1;',begin)
  s=s[:end]+'''    for (entryIndex = entryIndexLo; entryIndex <= entryIndexHi; entryIndex++)
        modelos_m3_surface_write(pMemDesc, (NvU64)entryIndex * pLevelFmt->entrySize, entryValue.v8, pLevelFmt->entrySize);
'''+s[end:]
  begin=s.index('_bar2WalkCBUpdatePde\n');end=s.index('    return NV_TRUE;',begin)
  s=s[:end]+'''    modelos_m3_surface_write(pMemDesc, entryOffset, entry.v8, pLevelFmt->entrySize);
'''+s[end:]
  anchor='unmap_and_exit:\n';assert s.count(anchor)==1
  s=s.replace(anchor,anchor+'''    modelos_m3_surface_write(pOutputBufferDesc, firstEntryOffset, pStagingBufferMapping, entryRangeSize);
''')
  p.write_text(pre+s)
 # Upgrade an already patched private tree as well as a fresh one. Only BAR
 # page-table callbacks may record SYS inputs; generic SYS transfers can
 # contain live device timestamps and are handled by their existing typing.
 for relative in ('src/nvidia/src/kernel/gpu/bus/arch/maxwell/kern_bus_gm107.c',
                  'src/nvidia/src/kernel/gpu/mmu/bar2_walk.c',
                  'src/nvidia/src/kernel/gpu/mmu/gmmu_walk.c',
                  'src/nvidia/src/kernel/gpu/mem_mgr/arch/maxwell/virt_mem_allocator_gm107.c'):
  p=nv/relative;s=p.read_text();p.write_text(s.replace('modelos_m3_surface_write','modelos_m3_page_table_write'))
 p=nv/'src/nvidia/src/kernel/gpu/mmu/gmmu_walk.c';s=p.read_text()
 if 'M3 explicit SYS directory write'not in s:
  anchor='''                                    transferFlags));
    }

    return NV_TRUE;''';assert s.count(anchor)==1
  s=s.replace(anchor,'''                                    transferFlags));
        /* M3 explicit SYS directory write; generic SYS writes stay untyped. */
        if (memdescGetAddressSpace(pMemDesc[i]) == ADDR_SYSMEM)
            modelos_m3_page_table_write(pMemDesc[i], dest.offset, entry.v8, pLevelFmt->entrySize);
    }

    return NV_TRUE;''');p.write_text(s)
