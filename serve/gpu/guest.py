#!/usr/bin/env python3
"""Stock boot-payload adapter for the shared plan-v2 evaluation launcher.

Caller holds gpu.lock. This file owns initramfs/job plumbing, not QEMU policy.
"""
import argparse
import json
import lzma
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from serve.eval.guest import launch,DEVICES,vendor
p=argparse.ArgumentParser();p.add_argument('name');p.add_argument('job',type=Path);a=p.parse_args()
base=Path('/workspaces/gpu');run=base/'runs'/a.name;run.mkdir(parents=True,exist_ok=False)
kernel=Path('/workspaces/serve/toolchain/boot/vmlinuz-6.12.113+deb13-amd64')
if not kernel.exists():kernel=Path('/boot/vmlinuz-6.12.113+deb13-amd64')
def devices():
    return {d:dict(vendor='0x%04x'%int.from_bytes((Path('/sys/bus/pci/devices')/d/'config').open('rb').read(2),'little'),driver=(Path('/sys/bus/pci/devices')/d/'driver').resolve().name)for d in DEVICES}
before=devices();assert vendor()==0x10de and all(d['driver']=='vfio-pci'for d in before.values())
root=run/'boot';shutil.copytree('/workspaces/engine/boot',root,copy_function=os.link,symlinks=True)
modules=Path('/workspaces/build/perf/root/lib/modules/6.12.113+deb13-amd64/kernel')
paths=['net/core/failover','drivers/net/net_failover','drivers/net/virtio_net']
for name in paths:
    (root/(Path(name).name+'.ko')).write_bytes(lzma.decompress((modules/(name+'.ko.xz')).read_bytes()))
init=(root/'init').read_text();assert init.count('/workspaces/build/perf/job.sh')==1
network='\n'.join('insmod /'+Path(name).name+'.ko || poweroff -f'for name in paths)
network+='\nip link set eth0 up\nip addr add 10.0.2.15/24 dev eth0\necho GPU_LAUNCHER_READY\n'
network+='while ! test -f '+'/sysroot'+str(run/'launch-go')+'; do sleep 0.05; done\n'
init=init.replace('echo PERF_DRIVER_READY',network+'echo PERF_DRIVER_READY').replace('/workspaces/build/perf/job.sh',str(run/'job.sh'))
(root/'init').unlink();(root/'init').write_text(init);(root/'init').chmod(0o755)
shutil.copyfile(a.job,run/'job.sh')
subprocess.run(['bash','-c','find . -print0 | cpio --null -o -H newc 2>/dev/null | gzip -n -1 > ../init.cpio.gz'],cwd=root,check=True)
local=base/'local';local.mkdir(exist_ok=True)
# Only payload and shares. CPU/RAM/PCI/network/disk/firmware come from launch().
command=['qemu-system-x86_64','-kernel',str(kernel),'-initrd',str(run/'init.cpio.gz'),'-append','console=ttyS0 panic=-1 efi=noruntime','-virtfs','local,path=/workspaces/build/perf/root,mount_tag=perfroot,security_model=none,readonly=on','-virtfs','local,path=/workspaces,mount_tag=workspace,security_model=none','-virtfs',f'local,path={local},mount_tag=perflocal,security_model=none']
start=time.monotonic();status=-1;error=None
try:
    with launch(command,run,profile='small',lock_held=True)as vm:
        deadline=time.monotonic()+60
        while vm.poll()is None and time.monotonic()<deadline:
            if 'GPU_LAUNCHER_READY' in(run/'eval-boot.log').read_text(errors='replace'):break
            time.sleep(.1)
        assert 'GPU_LAUNCHER_READY' in(run/'eval-boot.log').read_text(errors='replace'),'Stock diagnostic guest not ready'
        vm.verify();(run/'launch-go').write_text('shared launcher verified\n')
        try:status=vm.wait(timeout=480)
        except BaseException:vm.kill();vm.wait();raise
except BaseException as e:error=repr(e)
finally:
    after=devices();bad=vendor()==0xffff
    if bad:
        Path('/workspaces/logs/gpu-serve/GPU_NEEDS_HOST_REBOOT').write_text('0xffff after GPU diagnostic '+str(run)+'\n')
    boot=run/'eval-boot.log';text=boot.read_text(errors='replace')if boot.exists()else''
    (run/'console.log').symlink_to('eval-boot.log')
    passed='PERF_JOB_EXIT=0'in text and after==before and not bad and status==0 and error is None
    (run/'guest.json').write_text(json.dumps(dict(pass_=passed,before=before,after=after,seconds=time.monotonic()-start,launcher=str(run/'launcher.json'),error=error),indent=2)+'\n')
print('GPU_GUEST',a.name,'pass',passed,'gpu_stop',bad,'error',error,flush=True)
raise SystemExit(0 if passed else 1)
