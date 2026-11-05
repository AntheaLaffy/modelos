#!/usr/bin/env python3
"""Pinned full-RM capture source; no RM pruning, no producer tree mutations."""
import json,shutil,subprocess
from pathlib import Path
HERE=Path(__file__).resolve().parent;BASE=Path('/workspaces/hw/m3');NV=BASE/'driver';LINUX=BASE/'linux';OUT=BASE/'build'

def replace(path,old,new):
 s=path.read_text();assert s.count(old)==1,(path,old,s.count(old));path.write_text(s.replace(old,new))
def show(repo,revision,path):return subprocess.check_output(['git','-C',str(repo),'show',revision+':'+path])
def main():
 assert subprocess.check_output(['git','-C',str(NV),'rev-parse','HEAD'],text=True).strip()=='7beb63f49b443ef2c0c80af7d7b5c2bc48aa36b5'
 assert subprocess.check_output(['git','-C',str(LINUX),'rev-parse','HEAD'],text=True).strip()=='6a108415b0178979ecf77b337cbe02581a78d65b'
 OUT.mkdir(exist_ok=True);inputs=BASE/'inputs';inputs.mkdir(exist_ok=True)
 for name in ['image.py','decode.py','normalize.py','workload-image.json']:
  (inputs/name).write_bytes(show(HERE.parents[2],'5d306454ca2906e3ff6b3b1b084e657180d541ab','serve/gpu-l1/'+name))
 (OUT/'init/modelos_l1').mkdir(parents=True,exist_ok=True)
 subprocess.run(['python3',str(inputs/'image.py'),'header',str(inputs/'workload-image.json'),str(OUT/'init/modelos_l1/l1-image.h')],check=True)
 target=LINUX/'init/modelos_m3';target.mkdir(exist_ok=True)
 shutil.copyfile(HERE/'capture.c',target/'capture.c');(target/'Makefile').write_text('obj-y += capture.o\n')
 shutil.copyfile(HERE/'modelos_m3.h',LINUX/'include/linux/modelos_m3.h')
 with(LINUX/'init/Makefile').open('a')as f:f.write('\nobj-y += modelos_m3/\n')
 replace(LINUX/'arch/x86/kernel/setup.c','\te820__memblock_setup();','\te820__memblock_setup();\n\tmodelos_m3_reserve();')
 with(LINUX/'arch/x86/kernel/setup.c').open('r+')as f:s=f.read();f.seek(0);f.write('#include <linux/modelos_m3.h>\n'+s)
 # Full recorder hooks, not the later RM pruning branch. Common MMIO access
 # macros serialize each access and its tape record. Capture stock RPC/GMC
 # payloads and physical system-memory mappings through the established hooks.
 stock=Path('/workspaces/l2/nvidia');pin='8776eb83c6f5e3d921503d00824d59d8b9a20852'
 for name in ['src/nvidia/arch/nvalloc/unix/include/nv-priv.h','src/nvidia/src/kernel/gpu/gsp/kernel_gsp.c','src/nvidia/src/kernel/gpu/gsp/message_queue_cpu.c','src/nvidia/src/kernel/gpu/mem_mgr/mem_desc.c']:
  (NV/name).write_bytes(show(stock,pin,name))
 replace(NV/'kernel-open/nvidia/nvidia-sources.Kbuild','NVIDIA_SOURCES += nvidia/l2-counts.c','')
 p=NV/'kernel-open/nvidia/os-interface.c';s=p.read_text();s='#include <linux/modelos_m3.h>\n'+s
 old='    if (!NV_MAY_SLEEP())\n    {\n        if (alloc_size <= KMALLOC_LIMIT)';assert old in s
 s=s.replace(old,'''    *address = modelos_m3_alloc(alloc_size, 16, 1, false);
    NV_MEM_TRACKING_HIDE_SIZE(address, alloc_size);
    return *address ? NV_OK : NV_ERR_NO_MEMORY;

'''+old)
 old='    NV_MEM_TRACKING_RETRIEVE_SIZE(address, size);';assert s.count(old)==1
 s=s.replace(old,old+'\n    if (modelos_m3_owned(address)) { modelos_m3_free(address); return; }')
 p.write_text(s)
 p=NV/'kernel-open/nvidia/nv-vm.c';s='#include <linux/modelos_m3.h>\n'+p.read_text()
 s=s.replace('    at->flags.pool = !(gfp_mask & NV_GFP_DMA32) &&','    at->flags.pool = false && !(gfp_mask & NV_GFP_DMA32) &&')
 old='        if (at->flags.node)\n        {\n            unsigned long ptr = 0ULL;';assert s.count(old)==1
 s=s.replace(old,'''        if (true) {
            virt_addr = (unsigned long)modelos_m3_alloc(PAGE_SIZE << at->order,
                PAGE_SIZE << at->order, 2, !!(gfp_mask & NV_GFP_DMA32));
        }
        else '''+old.strip())
 old='            NV_FREE_PAGES(page_ptr->virt_addr, at->order);';assert s.count(old)==1
 s=s.replace(old,'''            if (modelos_m3_owned((void *)page_ptr->virt_addr))
                modelos_m3_free((void *)page_ptr->virt_addr);
            else
'''+old)
 p.write_text(s)
 link=LINUX/'drivers/modelos-nvidia'
 if link.is_symlink():link.unlink()
 assert not link.exists();link.symlink_to(NV/'kernel-open')
 shutil.copyfile(HERE.parents[2]/'serve/gpu-l2/native.config',OUT/'.config')
 config=LINUX/'scripts/config'
 for key,value in [('NR_CPUS','20')]:subprocess.run([str(config),'--file',str(OUT/'.config'),'--set-val',key,value],check=True)
 for key in ['RANDOMIZE_BASE','RANDOMIZE_MEMORY']:subprocess.run([str(config),'--file',str(OUT/'.config'),'--disable',key],check=True)
 for key,value in [('EXTRA_FIRMWARE','nvidia/615.78.08/gsp_ga10x.bin nvidia/615.78.08/ucodes_ga10x.bin'),('EXTRA_FIRMWARE_DIR','/workspaces/l2/firmware')]:subprocess.run([str(config),'--file',str(OUT/'.config'),'--set-str',key,value],check=True)

 p=LINUX/'init/modelos_l1/replay.c';s=p.read_text();s='#include <linux/modelos_m3.h>\n#include <asm/io.h>\n'+s
 anchor=' NvU32 q[96],push[12],constants[228]={0};';assert s.count(anchor)==1
 s=s.replace(anchor,' l2_record(11,0,"ready-to-submit",15);\n'+anchor)
 anchor=' pr_info("L1_REPLAY_PERSISTENT_PASS words=32 first=7 last=100 cpl=0 no_userspace=1\\n");';assert s.count(anchor)==1
 s=s.replace(anchor,anchor+'\n l2_record(11,0,"cubin-complete",14);l2_counts_dump();')
 p.write_text(s)
 p=NV/'src/nvidia/src/kernel/gpu/gsp/arch/hopper/kernel_gsp_gh100.c';s=p.read_text();anchor='        NV_CHECK_OK_OR_RETURN(LEVEL_ERROR, kfspSendBootCommands_HAL(pGpu, pKernelFsp));';assert s.count(anchor)==1
 s='extern void modelos_m3_snapshot(const char *);\n'+s
 s=s.replace(anchor,'        modelos_m3_snapshot("before-fsp-boot-commands");\n'+anchor);p.write_text(s)

 p=NV/'kernel-open/common/inc/nv-linux.h';s=p.read_text();s='#include <linux/modelos_m3.h>\n'+s
 for old in ['kmalloc(size, NV_GFP_KERNEL)','kzalloc(size, NV_GFP_KERNEL)','kmalloc(size, NV_GFP_ATOMIC)','kmalloc(size, NV_GFP_NO_OOM)']:
  assert old in s;s=s.replace(old,'modelos_m3_alloc(size, 16, 3, false)')
 old='        kfree((void *) (ptr));';assert s.count(old)==1
 s=s.replace(old,'        if (modelos_m3_owned((void *)(ptr))) modelos_m3_free((void *)(ptr)); else '+old.strip())
 old='    vfree(ptr);';assert s.count(old)==1;s=s.replace(old,'    if (modelos_m3_owned(ptr)) { modelos_m3_free(ptr); return; }\n'+old)
 old='static inline void *nv_vmalloc(unsigned long size, gfp_t flags)\n{';assert s.count(old)==1
 s=s.replace(old,old+'\n    return modelos_m3_alloc(size, 16, 3, false);')
 p.write_text(s)
 p=NV/'kernel-open/nvidia/nv.c';s=p.read_text();s='#include <linux/modelos_m3.h>\n'+s
 old='        at->page_table = kvzalloc(pt_size, NV_GFP_KERNEL);';assert s.count(old)==1;s=s.replace(old,'        at->page_table = modelos_m3_alloc(pt_size, 16, 3, false);')
 old='        kvfree(at->page_table);';assert s.count(old)==1;s=s.replace(old,'        modelos_m3_free(at->page_table);')
 p.write_text(s)
 from extend_capture import extend
 extend(LINUX,NV)
 print('M3 capture sources prepared')
if __name__=='__main__':main()
