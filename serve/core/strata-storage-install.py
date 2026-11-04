#!/usr/bin/env python3
"""Install into a private generated kernel source; replace hardlinks atomically."""
import argparse
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('kernel', type=Path)
a = p.parse_args()
root = a.kernel.resolve()
assert root.is_relative_to('/workspaces') and root != Path('/workspaces/src/linux-serve')
source = Path(__file__).resolve().parent


def write(path, text):
    temp = path.with_name(path.name+'.strata-new')
    temp.write_text(text)
    temp.replace(path)


target = root/'init/modelos_strata'
target.mkdir(exist_ok=True)
write(target/'modelos_strata.c', (source/'strata-storage.c').read_text())
write(target/'strata-storage.h', (source/'strata-storage.h').read_text())
for name in ('strata-image.c','strata-image.h','strata-bank.c','strata-tier.c','strata-tier.h','strata-cpu.h'):
    write(target/name.replace('-', '_') if name.endswith('.c') else target/name, (source/name).read_text())
# Reuse the recorder's hash implementation, changing only its C type/name for
# the kernel ABI. There is one format implementation, not a second checksum.
recorder=(source.parent/'kernels/image-recorder.c').read_text()
begin=recorder.index('static uint64_t image_hash(')
end=recorder.index('\n}',begin)+2
body=recorder[begin:end].replace('uint64_t','u64').replace('image_hash','mos_strata_recorded_hash')
write(target/'strata-recorded-hash.h',body+'\n')
write(target/'Makefile', 'obj-y += modelos_strata.o strata_image.o strata_bank.o strata_tier.o\n')
cpu = Path('/workspaces/build/core-strata/cpu-production')
if (cpu/'cpu-probe-data.h').exists():
    for name in ('strata-cpu.h', 'strata-cpu-worker.h', 'strata-cpu-worker.c', 'strata-cpu-compat.c', 'strata-cpu-probe.c','strata-cpu-pool.c','strata-cpu-pool.h','strata-cpu-pool-probe.c'):
        write(target/name.replace('-', '_') if name.endswith('.c') else target/name, (source/name).read_text())
    write(target/'cpu-probe-data.h', (cpu/'cpu-probe-data.h').read_text())
    path = target/'strata_cpu_math.o_shipped'
    temp = path.with_suffix('.new')
    temp.write_bytes((cpu/'production.o').read_bytes())
    temp.replace(path)
    write(target/'Makefile', '''obj-y += modelos_strata.o strata_image.o strata_bank.o strata_tier.o
obj-$(CONFIG_MODELOS_STRATA_CPU) += strata_cpu_math.o strata_cpu_worker.o strata_cpu_compat.o strata_cpu_probe.o strata_cpu_pool.o strata_cpu_pool_probe.o
''')
dispatch=Path('/workspaces/build/core-strata/cpu-dispatch/dispatch.o')
if dispatch.exists():
    for name in ('strata-dispatch-native.c','strata-dispatch-native.h','strata-dispatch.h'):
        write(target/name.replace('-','_') if name.endswith('.c') else target/name,(source/name).read_text())
    path=target/'strata_dispatch_math.o_shipped';temp=path.with_suffix('.new')
    temp.write_bytes(dispatch.read_bytes());temp.replace(path)
    makefile=target/'Makefile'
    write(makefile,makefile.read_text()+'obj-$(CONFIG_MODELOS_STRATA_DISPATCH) += strata_dispatch_math.o strata_dispatch_native.o\n')
path = root/'init/Makefile'
text = path.read_text()
if 'CONFIG_MODELOS_STRATA_STORAGE' not in text:
    write(path, text+'\nobj-$(CONFIG_MODELOS_STRATA_STORAGE) += modelos_strata/\n')
path = root/'init/Kconfig'
text = path.read_text()
if 'config MODELOS_STRATA_STORAGE' not in text:
    write(path, text+'''\nconfig MODELOS_STRATA_STORAGE
	bool "Model Image direct block reads"
	depends on MODELOS_KERNEL_ONLY && VIRTIO_PCI
	help
	  Instance-owned kernel buffers and existing block/virtio drivers. No
	  userspace helper, filesystem, page cache or replacement compute kernel.
''')
print('STRATA_STORAGE_INSTALLED', root)

path = root/'init/Kconfig'
text = path.read_text()
if 'config MODELOS_STRATA_CPU' not in text:
    write(path, text+'''\nconfig MODELOS_STRATA_CPU
	bool "Pinned Strata production CPU expert workers"
	depends on MODELOS_STRATA_STORAGE && X86_64
	help
	  Existing NVFP4 AVX2/ggml/libm object, executed on pinned kernel
	  threads in allocation-free FPU sections. No user entry or runtime.
''')

path=root/'init/Kconfig'
text=path.read_text()
write(path,text.replace('depends on MODELOS_KERNEL_ONLY && BLOCK && VIRTIO_BLK','depends on MODELOS_KERNEL_ONLY && VIRTIO_PCI'))

path=root/'init/Kconfig'
text=path.read_text()
if 'config MODELOS_STRATA_DISPATCH' not in text:
    write(path,text+"\nconfig MODELOS_STRATA_DISPATCH\n\tbool \"Strata production host coordinator\"\n\tdepends on MODELOS_STRATA_CPU && X86_64\n")

ple=Path('/workspaces/build/core-strata/cpu-ple/ple.o')
if ple.exists():
    write(target/'strata-ple.h',(source/'strata-ple.h').read_text())
    path=target/'strata_ple_math.o_shipped';temp=path.with_suffix('.new')
    temp.write_bytes(ple.read_bytes());temp.replace(path)
    makefile=target/'Makefile'
    write(makefile,makefile.read_text()+'obj-$(CONFIG_MODELOS_STRATA_PLE) += strata_ple_math.o\n')
path=root/'init/Kconfig';text=path.read_text()
if 'config MODELOS_STRATA_PLE' not in text:
    write(path,text+'\nconfig MODELOS_STRATA_PLE\n\tbool "Strata production n-gram hash and row decoder"\n\tdepends on MODELOS_STRATA_DISPATCH && X86_64\n')
