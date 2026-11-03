#!/usr/bin/env python3
"""Run a complete copied Qwen launch set without CUDA userspace; use flock externally."""
import importlib.util
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

from guest import BASE, DEVICES, STOP, devices, sha

ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else BASE / 'composed'


def main():
    spec = importlib.util.spec_from_file_location('native_guest', Path(__file__).with_name('native-guest.py'))
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    before = devices()
    assert not STOP.exists() and before[DEVICES[0]]['vendor'] == '0x10de', before
    assert all(d['driver'] == 'vfio-pci' for d in before.values()), before
    binding = json.loads((ROOT / 'binding.json').read_text())
    run = BASE / (time.strftime('%Y%m%dT%H%M%SZ', time.gmtime()) + '-native-compose')
    run.mkdir()
    shutil.copyfile('/usr/share/OVMF/OVMF_VARS_4M.fd', run / 'vars.fd')
    image = ROOT / 'native/arch/x86/boot/bzImage'
    qmp = run / 'qmp.sock'
    cmd = ['qemu-system-x86_64', '-machine', 'q35,accel=kvm', '-cpu', 'host,host-phys-bits=on',
           '-global', 'q35-pcihost.pci-hole64-size=128G', '-smp', '4', '-m', '24576',
           '-nodefaults', '-display', 'none', '-serial', 'stdio', '-no-reboot', '-monitor', 'none', '-net', 'none',
           '-qmp', f'unix:{qmp},server=on,wait=off', '-kernel', str(image),
           '-append', 'console=ttyS0,115200 earlyprintk=serial,ttyS0,115200 printk.time=1 panic=-1 '
           f'keep_bootcon efi=noruntime memmap={binding["reserved_bytes"] // 1024}K$0x100000000',
           '-drive', 'if=pflash,format=raw,unit=0,file=/usr/share/OVMF/OVMF_CODE_4M.fd,readonly=on',
           '-drive', f'if=pflash,format=raw,unit=1,file={run}/vars.fd',
           '-device', f'loader,file={binding["snapshot"]}/memory.bin,addr={binding["data_phys"]},force-raw=on',
           '-device', f'loader,file={ROOT}/modules.bin,addr={binding["modules_phys"]},force-raw=on']
    for device in DEVICES:
        cmd += ['-device', 'vfio-pci,host=' + device]
    manifest = {'command': cmd, 'before': before, 'image_sha256': sha(image), 'snapshot': binding['snapshot']}
    boot = run / 'boot.log'
    begin = time.monotonic()
    budget = max(300, binding['data_bytes'] // (16 * 1024 * 1024) + 180)
    print('COMPOSE_NATIVE_START', run, flush=True)
    try:
        with boot.open('wb') as log:
            process = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            try:
                while process.poll() is None and time.monotonic() - begin < budget:
                    text = boot.read_text(errors='replace')
                    if 'MODELOS_READY' in text or 'Kernel panic' in text or 'L1_COMPOSE_SUBMIT_FAIL' in text:
                        break
                    time.sleep(.2)
                if process.poll() is None:
                    helper.quit_guest(qmp)
                manifest['qemu_exit'] = process.wait(timeout=15)
            except BaseException:
                process.kill()
                process.wait()
                raise
    finally:
        text = boot.read_text(errors='replace')
        manifest['after'] = devices()
        manifest['wall_seconds'] = time.monotonic() - begin
        if manifest['after'][DEVICES[0]]['vendor'] == '0xffff':
            STOP.write_text('GPU vendor 0xffff after composed Qwen; stop GPU work.\n')
        rows = [tuple(map(int, m)) for m in re.findall(r'L1_COMPOSE_TOKEN request=(\d+) index=(\d+) id=(\d+) stock=(\d+) fp32=(\d+)', text)]
        manifest.update(generated=len(rows), stock_matched=sum(x[2] == x[3] for x in rows),
                        fp32_matched=sum(x[2] == x[4] for x in rows))
        expected = binding.get('expected_tokens', 320)
        manifest['pass'] = (len(rows) == expected and manifest['stock_matched'] == expected and
                            'L1_RM_CONTEXT cpl=0 mm=none' in text and 'MODELOS_READY' in text and
                            manifest.get('qemu_exit') == 0 and before == manifest['after'])
        (run / 'result.json').write_text(json.dumps(manifest, indent=2) + '\n')
        print('COMPOSE_NATIVE_END', run, manifest['pass'], manifest['generated'],
              manifest['stock_matched'], manifest['after'], flush=True)
    raise SystemExit(0 if manifest['pass'] else 1)


if __name__ == '__main__':
    main()
