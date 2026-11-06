#!/usr/bin/env python3
"""One bounded reference VM; never binds, resets or recovers a host device."""
import fcntl
import json
from pathlib import Path
import subprocess
import time

ROOT=Path('/workspaces/build/gpu-serve/reference')
LOG=Path('/workspaces/logs/gpu-serve')
REPORT=Path('/workspaces/repository/docs/gpu-serve')
DEVICES=('0000:02:00.0','0000:02:00.1','0000:00:0d.0','0000:00:0d.2')
ROOT.mkdir(parents=True,exist_ok=True)
LOG.mkdir(parents=True,exist_ok=True)
REPORT.mkdir(parents=True,exist_ok=True)
lock=(ROOT.parent/'vfio.lock').open('w')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)

def devices():
    out={}
    for name in DEVICES:
        p=Path('/sys/bus/pci/devices')/name
        out[name]={'vendor':(p/'vendor').read_text().strip(),
                   'driver':(p/'driver').resolve().name}
    return out

before=devices()
assert all(x['driver']=='vfio-pci' for x in before.values()),before
assert before[DEVICES[0]]['vendor']=='0x10de',before
assert not (LOG/'GPU_NEEDS_HOST_REBOOT').exists(),'Previous GPU failure requires external host recovery'
args=['qemu-system-x86_64','-machine','q35,accel=kvm',
      '-cpu','host,host-phys-bits=on','-global','q35-pcihost.pci-hole64-size=128G',
      '-smp','4','-m','8192','-nographic','-no-reboot','-monitor','none',
      '-kernel','/boot/vmlinuz-6.12.113+deb13-amd64',
      '-initrd',str(ROOT/'init.cpio.gz'),'-append','console=ttyS0 panic=-1 loglevel=6']
for name in DEVICES:args+=['-device',f'vfio-pci,host={name}']
record={'classification':'ordinary Linux reference, not ModelOS',
        'before':before,'command':args,'started_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
started=time.monotonic()
with (LOG/'reference-boot.log').open('w',buffering=1) as log:
    log.write('REFERENCE_QEMU '+json.dumps(args)+'\n')
    try:
        process=subprocess.run(args,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,timeout=300)
        record['qemu_exit']=process.returncode
    except subprocess.TimeoutExpired:
        record['qemu_exit']='timeout; this runner terminated its own QEMU'
record['wall_seconds']=time.monotonic()-started
time.sleep(3)
record['after']=devices()
record['needs_host_reboot']=record['after'][DEVICES[0]]['vendor']=='0xffff'
if record['needs_host_reboot']:
    (LOG/'GPU_NEEDS_HOST_REBOOT').write_text('GPU vendor is 0xffff after reference VM exit; stop GPU work.\n')
text=(LOG/'reference-boot.log').read_text(errors='replace')
record['compute_pass']='REFERENCE_COMPUTE_PASS words=32 first=7 last=100' in text and 'REFERENCE_EXEC_EXIT=0' in text
record['pass']=record['compute_pass'] and record['qemu_exit']==0
record['artifacts']=(ROOT/'SHA256SUMS').read_text().splitlines()
(REPORT/'reference-result.json').write_text(json.dumps(record,indent=2)+'\n')
(REPORT/'reference-boot.log').write_text(text)
print(json.dumps(record,indent=2),flush=True)
raise SystemExit(0 if record['pass'] else 1)
