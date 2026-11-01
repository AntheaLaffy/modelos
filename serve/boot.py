#!/usr/bin/env python3
"""Boot only this lane's 4-GiB / four-vCPU VM, with a loopback user-net forward."""
import fcntl
import hashlib
import json
from pathlib import Path
import socket
import subprocess
import time

BUILD = Path('/workspaces/build/serve')
LOGS = Path('/workspaces/logs/serve')
BUILD.mkdir(parents=True, exist_ok=True)
LOGS.mkdir(parents=True, exist_ok=True)
lock = (BUILD/'vm.lock').open('w')
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
qmp = BUILD/'qmp.sock'
qmp.unlink(missing_ok=True)
weights = Path('/workspaces/models/qwen3-0.6b/qwen3-bf16.bin')
image = BUILD/'kernel/arch/x86/boot/bzImage'
assert weights.stat().st_size < 1280 * 1024**2
with socket.socket() as probe:
    probe.bind(('127.0.0.1', 0))
    port = probe.getsockname()[1]
args = ['qemu-system-x86_64', '-machine', 'pc,accel=kvm', '-cpu', 'host',
        '-m', '4096', '-smp', '4', '-nodefaults', '-display', 'none',
        '-monitor', 'none', '-serial', 'stdio', '-no-reboot',
        '-qmp', f'unix:{qmp},server=on,wait=off', '-kernel', str(image),
        '-device', f'loader,file={weights},addr=0x40000000,force-raw=on',
        '-netdev', f'user,id=n0,restrict=on,hostfwd=tcp:127.0.0.1:{port}-:7373',
        '-device', 'virtio-net-pci,netdev=n0', '-append',
        'console=ttyS0,115200 earlyprintk=serial,ttyS0,115200 keep_bootcon printk.time=1 panic=-1 memmap=1280M$0x40000000 '
        'ip=10.0.2.15::10.0.2.2:255.255.255.0:modelos:eth0:off']
assert '-initrd' not in args
with (LOGS/'boot.log').open('w', buffering=1) as log:
    log.write('QEMU_COMMAND '+json.dumps(args)+'\n')
    process = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
    status = dict(pid=process.pid, host='127.0.0.1', port=port, qmp=str(qmp),
                  started=time.time(), image_sha256=hashlib.sha256(image.read_bytes()).hexdigest(),
                  weights_bytes=weights.stat().st_size)
    (BUILD/'vm.json').write_text(json.dumps(status, indent=2)+'\n')
    print(json.dumps(status), flush=True)
    code = process.wait()
    log.write(f'QEMU_EXIT={code}\n')
    print('QEMU_EXIT', code, flush=True)
qmp.unlink(missing_ok=True)
raise SystemExit(code)
