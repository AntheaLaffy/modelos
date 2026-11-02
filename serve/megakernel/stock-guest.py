#!/usr/bin/env python3
"""One stock-driver qualification guest. Caller owns /workspaces/gpu.lock."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

BASE = Path('/workspaces/megakernel')
DEVICES = ('0000:02:00.0', '0000:02:00.1', '0000:00:0d.0', '0000:00:0d.2')
STOP = Path('/workspaces/logs/gpu-serve/GPU_NEEDS_HOST_REBOOT')
parser = argparse.ArgumentParser()
parser.add_argument('--job', type=Path, default=BASE / 'job.sh')
args = parser.parse_args()

def devices():
    return {d: {'vendor': (Path('/sys/bus/pci/devices') / d / 'vendor').read_text().strip(),
                'driver': (Path('/sys/bus/pci/devices') / d / 'driver').resolve().name}
            for d in DEVICES}

def sha(path):
    return hashlib.file_digest(open(path, 'rb'), 'sha256').hexdigest()

with open('/workspaces/gpu.lock', 'a') as check:
    try:
        fcntl.flock(check, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        pass
    else:
        raise SystemExit('caller must hold flock /workspaces/gpu.lock')

before = devices()
if STOP.exists() or before[DEVICES[0]]['vendor'] != '0x10de':
    raise SystemExit('GPU stop condition; no guest started')
assert all(v['driver'] == 'vfio-pci' for v in before.values()), before
run = BASE / 'runs' / time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())
run.mkdir(parents=True)
shutil.copyfile('/usr/share/OVMF/OVMF_VARS_4M.fd', run / 'vars.fd')
job = args.job
shutil.copyfile(job, BASE / 'active-job.sh')
cmd = ['qemu-system-x86_64', '-machine', 'q35,accel=kvm', '-cpu', 'host,host-phys-bits=on',
       '-global', 'q35-pcihost.pci-hole64-size=128G', '-smp', '4', '-m', '24576',
       '-nodefaults', '-display', 'none', '-serial', 'stdio', '-no-reboot', '-monitor', 'none',
       '-net', 'none', '-kernel', '/boot/vmlinuz-6.12.113+deb13-amd64',
       '-initrd', str(BASE / 'init.cpio.gz'), '-append', 'console=ttyS0 panic=-1 efi=noruntime',
       '-virtfs', 'local,path=/workspaces/build/perf/root,mount_tag=perfroot,security_model=none,readonly=on',
       '-virtfs', 'local,path=/workspaces,mount_tag=workspace,security_model=none',
       '-virtfs', f'local,path={BASE},mount_tag=perflocal,security_model=none',
       '-drive', 'if=pflash,format=raw,unit=0,file=/usr/share/OVMF/OVMF_CODE_4M.fd,readonly=on',
       '-drive', f'if=pflash,format=raw,unit=1,file={run}/vars.fd']
for d in DEVICES:
    cmd += ['-device', 'vfio-pci,host=' + d]
manifest = {'command': cmd, 'before': before, 'job': job.read_text(),
            'init_sha256': sha(BASE / 'init.cpio.gz'), 'job_sha256': sha(job),
            'boundary': 'stock Linux 6.12.113, NVIDIA 615.78.08, 4 vCPU, 24 GiB; not ModelOS'}
repo = Path(__file__).resolve().parents[2]
manifest['repository_revision'] = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip()
manifest['script_sha256'] = {p.name: sha(p) for p in Path(__file__).parent.glob('*.py')}
manifest['checkpoint_sha256'] = {p.name: sha(p) for p in Path('/workspaces/models/qwen3-0.6b/hf').glob('*.safetensors')}
print('MEGAKERNEL_GUEST_START', run, flush=True)
try:
    with (run / 'console.log').open('wb') as log:
        p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        try:
            manifest['qemu_exit'] = p.wait(timeout=int(os.getenv('MEGAKERNEL_GUEST_TIMEOUT', '3600')))
        except BaseException:
            p.kill()
            p.wait()
            raise
finally:
    manifest['after'] = devices()
    if manifest['after'][DEVICES[0]]['vendor'] == '0xffff':
        STOP.write_text('GPU vendor 0xffff after megakernel stock guest; stop GPU work.\n')
    manifest['console_sha256'] = sha(run / 'console.log')
    manifest['pass'] = ('PERF_JOB_EXIT=0' in (run / 'console.log').read_text(errors='replace')
                        and manifest.get('qemu_exit') == 0 and manifest['before'] == manifest['after'])
    (run / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('MEGAKERNEL_GUEST_END', run, json.dumps(manifest['after']), flush=True)
raise SystemExit(0 if manifest['pass'] else 1)
