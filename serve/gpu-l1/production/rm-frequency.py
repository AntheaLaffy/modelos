#!/usr/bin/env python3
"""Prepare a private RM overlay that reuses the kernel's calibrated TSC rate.

The original fallback samples the TSC around mdelay(250). When ModelOS has no
CPU_FREQ subsystem, the kernel's tsc_khz describes that same clock already.
All GPU firmware, kernels and initialization sequencing remain unchanged.
"""
import argparse,shutil
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--source',type=Path,default=Path('/workspaces/src/nvidia-modelos'))
p.add_argument('--output',type=Path,required=True)
a=p.parse_args();root=a.output.resolve();assert root.is_relative_to('/workspaces/serve')
root.mkdir(parents=True,exist_ok=False)
shutil.copytree(a.source/'kernel-open',root/'kernel-open',symlinks=True)
(root/'src').symlink_to((a.source/'src').resolve(),target_is_directory=True)
path=root/'kernel-open/nvidia/os-interface.c';text=path.read_text()
anchor='NvU64 NV_API_CALL os_get_cpu_frequency(void)\n{\n    NvU64 cpu_hz = 0;'
assert text.count(anchor)==1
replacement=anchor+'\n#if defined(CONFIG_MODELOS_NVIDIA) && defined(NVCPU_X86_64) && !defined(CONFIG_CPU_FREQ)\n    /* The original fallback measures TSC, not a changing core clock. */\n    extern unsigned int tsc_khz;\n    if (tsc_khz)\n        return (NvU64)tsc_khz * 1000;\n#endif'
path.write_text(text.replace(anchor,replacement))
print(root)
