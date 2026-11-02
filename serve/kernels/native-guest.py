#!/usr/bin/env python3
"""Run the copied-kernel fixture in the existing kernel-only L1 bring-up."""
import json
from pathlib import Path
import shutil
import socket
import subprocess
import time

from guest import BASE, DEVICES, REPO, STOP, devices, sha

def quit_guest(path):
    with socket.socket(socket.AF_UNIX) as s:
        s.settimeout(10);s.connect(str(path));stream=s.makefile('rwb',buffering=0)
        json.loads(stream.readline())
        for cmd in ('qmp_capabilities','quit'):
            stream.write((json.dumps({'execute':cmd})+'\n').encode())
            while True:
                response=json.loads(stream.readline())
                if 'error' in response:
                    raise RuntimeError(response)
                if 'return' in response:
                    break

def main():
    before=devices()
    assert not STOP.exists() and before[DEVICES[0]]['vendor']=='0x10de',before
    assert all(x['driver']=='vfio-pci' for x in before.values()),before
    binding=json.loads((REPO/'docs/kernels/native-binding.json').read_text())
    case='copy' if binding['entry']=='_small_copy_kernel' else 'prefill'
    if case=='prefill' and binding.get('query_tokens',128)!=128:case+='-q%d'%binding['query_tokens']
    run=BASE/(time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())+'-native-'+case)
    run.mkdir(parents=True,exist_ok=False)
    shutil.copyfile('/usr/share/OVMF/OVMF_VARS_4M.fd',run/'vars.fd')
    image=BASE/'native/arch/x86/boot/bzImage';qmp=run/'qmp.sock'
    cmd=['qemu-system-x86_64','-machine','q35,accel=kvm','-cpu','host,host-phys-bits=on',
         '-global','q35-pcihost.pci-hole64-size=128G','-smp','4','-m','8192',
         '-nodefaults','-display','none','-serial','stdio','-no-reboot','-monitor','none','-net','none',
         '-qmp',f'unix:{qmp},server=on,wait=off','-kernel',str(image),
         '-append','console=ttyS0,115200 earlyprintk=serial,ttyS0,115200 printk.time=1 panic=-1 keep_bootcon efi=noruntime',
         '-drive','if=pflash,format=raw,unit=0,file=/usr/share/OVMF/OVMF_CODE_4M.fd,readonly=on',
         '-drive',f'if=pflash,format=raw,unit=1,file={run}/vars.fd']
    for d in DEVICES:
        cmd+=['-device','vfio-pci,host='+d]
    manifest={'command':cmd,'before':before,'image_sha256':sha(image),
              'binding':binding,
              'config_sha256':sha(BASE/'native/.config'),
              'entry_audit':json.loads((BASE/'native-entry-audit.json').read_text())}
    boot=run/'boot.log';begin=time.monotonic()
    print('KERNEL_NATIVE_START',run,flush=True)
    try:
        with boot.open('wb') as log:
            process=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            try:
                while process.poll() is None and time.monotonic()-begin<300:
                    text=boot.read_text(errors='replace')
                    if 'MODELOS_READY' in text or 'Kernel panic' in text:
                        break
                    time.sleep(.2)
                if process.poll() is None:
                    quit_guest(qmp)
                manifest['qemu_exit']=process.wait(timeout=15)
            except BaseException:
                process.kill();process.wait();raise
    finally:
        text=boot.read_text(errors='replace')
        manifest['after']=devices();manifest['wall_seconds']=time.monotonic()-begin
        if manifest['after'][DEVICES[0]]['vendor']=='0xffff':
            STOP.write_text('GPU vendor 0xffff after copied-kernel fixture; stop GPU work.\n')
        manifest['boot_sha256']=sha(boot)
        manifest['pass']=text.count(manifest['binding'].get('fixture_marker','L1_PRODUCTION_PREFILL_PASS'))==3 and 'L1_RM_CONTEXT cpl=0 mm=none' in text and 'MODELOS_READY' in text and manifest.get('qemu_exit')==0 and before==manifest['after']
        (run/'result.json').write_text(json.dumps(manifest,indent=2)+'\n')
        shutil.copyfile(run/'result.json',REPO/('docs/kernels/native-'+case+'-result.json'))
        shutil.copyfile(boot,REPO/('docs/kernels/native-'+case+'-boot.log'))
        print('KERNEL_NATIVE_END',run,manifest['pass'],manifest['after'],flush=True)
    raise SystemExit(0 if manifest['pass'] else 1)

if __name__=='__main__':
    main()
