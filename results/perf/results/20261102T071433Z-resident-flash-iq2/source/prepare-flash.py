#!/usr/bin/env python3
"""CPU-only disk/init/tool preparation. Never modifies another lane's build."""
import hashlib
import json
import lzma
from pathlib import Path
import shutil
import subprocess

repo=Path('/workspaces/repository');base=Path('/tmp/modelos-perf')
inputs=repo/'docs/perf/results/flash-inputs';inputs.mkdir(exist_ok=True)
source=base/'engines/oom-homelab/projects/oom-inference';binary=base/'oom-target/release/oominf'
assert binary.is_file() and (base/'flash-disk.json').exists() and (base/'disks/flashnext.raw').is_file()
root=base/'disk-init-root'
if not root.exists():shutil.copytree('/workspaces/build/perf/init-root',root,symlinks=True)
modules=[]
for name in ('virtio_blk','ext4'):
    result=subprocess.check_output(['modprobe','--show-depends','-S','6.12.113+deb13-amd64',name],text=True)
    for line in result.splitlines():
        if not line.startswith('insmod '):continue
        p=Path(line.split()[1]);target=root/p.name.removesuffix('.xz')
        if target.name in modules:continue
        target.write_bytes(lzma.decompress(p.read_bytes()) if p.suffix=='.xz' else p.read_bytes());modules.append(target.name)
init=(repo/'serve/perf/init.sh').read_text()
insert='\n'.join('insmod /'+name+' || { echo PERF_DISK_MODULE_FAIL; poweroff -f; }' for name in modules)
insert+='\nmkdir -p /sysroot/tmp/offload\nmount -t ext4 -o ro,noload /dev/vda /sysroot/tmp/offload || { echo PERF_DISK_MOUNT_FAIL; poweroff -f; }\n'
assert init.count('ip link set lo up')==1
init=init.replace('ip link set lo up',insert+'\nip link set lo up')
(root/'init').write_text(init);(root/'init').chmod(0o755)
subprocess.run(['bash','-c','cd "$1"; find . -print0 | cpio --null -o -H newc 2>/dev/null | gzip -n -1 > "$2"','bash',str(root),str(base/'disk-init.cpio.gz')],check=True)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
metadata={'engine_git':subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip(),
    'engine_binary_sha256':sha(binary),'cuda_arch':'compute_120','build':'cargo build --release --locked -p oominf -j4; NVCC=/workspaces/build/perf/cuda/nvidia/cu13/bin/nvcc',
    'nvcc':subprocess.check_output(['/workspaces/build/perf/cuda/nvidia/cu13/bin/nvcc','--version'],text=True),
    'initrd_sha256':sha(base/'disk-init.cpio.gz'),'guest_ram_mib':30000,'guest_vcpus':24,
    'disk':json.loads((base/'flash-disk.json').read_text()),'model':json.loads((base/'flashnext-model-provenance.json').read_text())}
(inputs/'engine.json').write_text(json.dumps(metadata,indent=2)+'\n')
shutil.copyfile(base/'offload-download/flashnext.oom/index.json',inputs/'index.json')
shutil.copyfile(base/'offload-download/flashnext.oom/config.json',inputs/'config.json')
shutil.copyfile(root/'init',inputs/'init.sh')
print(json.dumps({k:v for k,v in metadata.items() if k!='model'},indent=2))
