#!/usr/bin/env bash
# Isolated VM: no network, disks, GPUs, passthrough or filesystem exports.
set -euo pipefail
profile=${1:-baseline}
out=${BUILD_ROOT:-/workspaces/build}/$profile
exec python3 - "$profile" "$out" "${ACCEL:-kvm}" "${BOOT_TIMEOUT:-15}" <<'PY'
import fcntl
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time

profile, out, accel, timeout = sys.argv[1:]
out = Path(out)
lock = (out.parent / 'modelos-vm.lock').open('w')
fcntl.flock(lock, fcntl.LOCK_EX)
qmp = out / 'qmp.sock'
qmp.unlink(missing_ok=True)
cmd = ['qemu-system-x86_64', '-machine', f'pc,accel={accel}', '-m', '1024',
       '-smp', '4', '-nodefaults', '-display', 'none', '-serial', 'stdio',
       '-monitor', 'none', '-no-reboot', '-qmp', f'unix:{qmp},server=on,wait=off',
       '-kernel', str(out / 'arch/x86/boot/bzImage')]
line = 'console=ttyS0,115200 earlyprintk=serial,ttyS0,115200 printk.time=1 panic=-1 keep_bootcon'
if accel == 'kvm':
    cmd += ['-cpu', 'host']
if profile in ('baseline', 'tiny'):
    cmd += ['-initrd', os.environ.get('INITRD', '/workspaces/build/baseline-initramfs.cpio.gz')]
    line += ' rdinit=/init'
line += ' ' + os.environ.get('KERNEL_CMDLINE_EXTRA', '')
cmd += ['-append', line]
print('VM_COMMAND ' + ' '.join(cmd), flush=True)
started = time.monotonic()
ready = []
proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT, text=True, bufsize=1)
def forward():
    for line in proc.stdout:
        print(line, end='', flush=True)
        if not ready and ('MODELOS_BASELINE_READY' in line or 'MODELOS_READY workers=' in line):
            ready.append(time.monotonic() - started)
reader = threading.Thread(target=forward)
reader.start()
try:
    code = proc.wait(timeout=float(timeout))
except subprocess.TimeoutExpired:
    # AppArmor in the original container denied cross-profile signals,
    # including timeout's SIGTERM/SIGKILL. QMP provides a clean VM lifecycle.
    with socket.socket(socket.AF_UNIX) as conn:
        conn.settimeout(5)
        conn.connect(str(qmp))
        stream = conn.makefile('rwb', buffering=0)
        json.loads(stream.readline())
        for command in ('qmp_capabilities', 'quit'):
            stream.write((json.dumps({'execute': command}) + '\n').encode())
            while True:
                reply = json.loads(stream.readline())
                if 'error' in reply:
                    raise RuntimeError(reply)
                if 'return' in reply:
                    break
    code = proc.wait(timeout=10)
    print('VM_QMP_QUIT', flush=True)
finally:
    if proc.poll() is not None:
        qmp.unlink(missing_ok=True)
reader.join(timeout=5)
if ready:
    print(f'VM_BOOT_WALL_SECONDS={ready[0]:.6f}', flush=True)
else:
    print('VM_READY_MARKER_MISSING', flush=True)
    code = code or 1
sys.exit(code)
PY
