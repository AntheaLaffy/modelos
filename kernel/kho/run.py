#!/usr/bin/env python3
"""Own one RAM-only KVM guest; quit by QMP after the warm receiver checks."""
import fcntl, json, re, socket, subprocess, sys, threading, time
from pathlib import Path
producer, initrd, out = map(Path, sys.argv[1:])
with (out.parent / 'modelos-vm.lock').open('a+') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    qmp = out / 'qmp.sock'
    qmp.unlink(missing_ok=True)
    cmd = ['qemu-system-x86_64', '-machine', 'pc,accel=kvm', '-cpu', 'host',
           '-smp', '4', '-m', '4096', '-nodefaults', '-display', 'none',
           '-serial', 'stdio', '-monitor', 'none', '-no-reboot',
           '-qmp', f'unix:{qmp},server=on,wait=off', '-kernel', str(producer),
           '-initrd', str(initrd), '-append',
           'console=ttyS0,115200 kho=on kho_scratch=256M reserve_mem=2M:4096:modelos-image panic=-1']
    print('VM_COMMAND ' + ' '.join(cmd), flush=True)
    lines = []
    def forward():
        for line in proc.stdout:
            lines.append(line)
            print(line, end='', flush=True)
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)
    thread = threading.Thread(target=forward)
    thread.start()
    deadline = time.monotonic() + 180
    passed = False
    checks, busy = [], set()
    while proc.poll() is None and time.monotonic() < deadline:
        text = ''.join(lines)
        checks = re.findall(r'MODELOS_KHO_RAM_PASS kho_boot=(\d) phys=(\S+) bytes=(\S+) fnv32=(\w+)', text)
        busy = {int(n) for n in re.findall(r'MODELOS_BUSY cpu=(\d) elapsed_s=20 .*cpl=0 mm=none', text)}
        if len(checks) == 2 and checks[0][0] == '0' and checks[1][0] == '1' and checks[0][1:] == checks[1][1:] and busy == {0, 1, 2, 3} and 'MODELOS_KTHREAD_EXIT result=37' in text:
            passed = True
            break
        time.sleep(.1)
    if proc.poll() is None:
        with socket.socket(socket.AF_UNIX) as conn:
            conn.settimeout(5)
            conn.connect(str(qmp))
            stream = conn.makefile('rwb', buffering=0)
            json.loads(stream.readline())
            for command in ('qmp_capabilities', 'quit'):
                stream.write((json.dumps({'execute': command}) + '\n').encode())
                while True:
                    reply = json.loads(stream.readline())
                    if 'error' in reply: raise RuntimeError(reply)
                    if 'return' in reply: break
        print('VM_QMP_QUIT', flush=True)
    code = proc.wait(timeout=10)
    thread.join(timeout=5)
    qmp.unlink(missing_ok=True)
    print(json.dumps({'pass': passed and code == 0, 'qemu_exit': code, 'checks': checks, 'busy_cpus': sorted(busy)}), flush=True)
    sys.exit(0 if passed and code == 0 else 1)
