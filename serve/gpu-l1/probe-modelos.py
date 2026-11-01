#!/usr/bin/env python3
"""Run one kernel-only GPU acceptance gate. Caller must hold gpu.lock."""
import hashlib
import os
import json
from pathlib import Path
import socket
import shutil
import subprocess
import time

BUILD=Path(os.environ.get('L1_KERNEL_BUILD','/workspaces/build/gpu-serve/modelos-l1'))
MEMORY=int(os.environ.get('L1_GUEST_MIB','8192'))
assert 512<=MEMORY<=32768
VCPUS=int(os.environ.get('L1_VCPUS','4'));assert 1<=VCPUS<=4
PHYSICAL=int(os.environ.get('L1_WEIGHTS_PHYS','0x100000000'),0)
GPU_BIAS=int(os.environ.get('L1_GPU_BIAS','0'),0)
STREAMS=int(os.environ.get('L1_STREAMS','1'));assert 1<=STREAMS<=4
TAG=os.environ.get('L1_RUN_TAG','')
assert not TAG or all(c.isalnum() or c in '-_' for c in TAG)
LOG=Path('/workspaces/logs/gpu-serve')
REPORT=Path('/workspaces/repository/docs/gpu-serve')
DEVICES=('0000:02:00.0','0000:02:00.1','0000:00:0d.0','0000:00:0d.2')

def devices():
    out={}
    for name in DEVICES:
        p=Path('/sys/bus/pci/devices')/name
        out[name]={'vendor':(p/'vendor').read_text().strip(),'driver':(p/'driver').resolve().name}
    return out

def quit_guest(path):
    with socket.socket(socket.AF_UNIX) as sock:
        sock.settimeout(10);sock.connect(str(path))
        stream=sock.makefile('rwb',buffering=0)
        json.loads(stream.readline())
        for command in ('qmp_capabilities','quit'):
            stream.write((json.dumps({'execute':command})+'\n').encode())
            while True:
                reply=json.loads(stream.readline())
                if 'error' in reply:raise RuntimeError(reply)
                if 'return' in reply:break

before=devices()
assert all(x['driver']=='vfio-pci' for x in before.values()),before
assert before[DEVICES[0]]['vendor']=='0x10de',before
assert not (LOG/'GPU_NEEDS_HOST_REBOOT').exists()
qmp=BUILD/'probe-qmp.sock';qmp.unlink(missing_ok=True)
image=BUILD/'arch/x86/boot/bzImage'
args=['qemu-system-x86_64','-machine','q35,accel=kvm','-cpu','host,host-phys-bits=on',
      '-global','q35-pcihost.pci-hole64-size=128G','-smp',str(VCPUS),'-m',str(MEMORY),
      '-nodefaults','-display','none','-serial','stdio','-no-reboot','-monitor','none','-net','none',
      '-qmp',f'unix:{qmp},server=on,wait=off','-kernel',str(image),
      '-append','console=ttyS0,115200 earlyprintk=serial,ttyS0,115200 printk.time=1 panic=-1 keep_bootcon']
if os.environ.get('L1_GATE')=='qwen':
    weights=Path('/workspaces/models/qwen3-0.6b/qwen3-bf16.bin')
    assert hashlib.sha256(weights.read_bytes()).hexdigest()=='15f274d4434191168c6f15fa249181aec8691cec378ae066e9e8843a9b171efb'
    args += ['-device',f'loader,file={weights},addr={PHYSICAL:#x},force-raw=on']
    args[args.index('-append')+1]+=f' memmap=1164292K${PHYSICAL:#x} l1_weights_phys={PHYSICAL:#x} l1_gpu_bias={GPU_BIAS:#x} l1_streams={STREAMS}'
for device in DEVICES:args+=['-device',f'vfio-pci,host={device}']
assert '-initrd' not in args
mode='uefi' if os.environ.get('L1_UEFI')=='1' else 'bios'
if mode=='uefi':
    firmware=Path('/usr/share/OVMF')
    code=firmware/'OVMF_CODE_4M.fd';variables=BUILD/'probe-vars.fd'
    assert code.exists()
    shutil.copyfile(firmware/'OVMF_VARS_4M.fd',variables)
    args += ['-drive',f'if=pflash,format=raw,unit=0,file={code},readonly=on',
             '-drive',f'if=pflash,format=raw,unit=1,file={variables}']
    args[args.index('-append')+1]+=' efi=noruntime'
archive=Path('/workspaces/traces/l1')/('kernel-'+mode+'-'+time.strftime('%Y%m%d-%H%M%S',time.gmtime()))
archive.mkdir(parents=True,exist_ok=False)
gate=os.environ.get('L1_GATE','probe')
assert gate in ('probe','resources','replay','qwen')
record={'classification':'kernel-only GPU/RM initialization prerequisite; no cubin replay',
        'mode':mode,'guest_mib':MEMORY,'vcpus':VCPUS,'streams':STREAMS,'weights_physical':PHYSICAL,'gpu_bias':GPU_BIAS,'archive':str(archive),'before':before,'command':args,'image_sha256':hashlib.sha256(image.read_bytes()).hexdigest()}
boot=LOG/'modelos-l1-probe.log'
started=time.monotonic()
with boot.open('w',buffering=1) as log:
    log.write('L1_KERNEL_QEMU '+json.dumps(args)+'\n')
    process=subprocess.Popen(args,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
    try:
        while time.monotonic()-started<int(os.environ.get('L1_TIMEOUT','180')) and process.poll() is None:
            text=boot.read_text(errors='replace')
            if 'MODELOS_READY' in text or 'Kernel panic' in text:break
            time.sleep(.2)
        if process.poll() is None:quit_guest(qmp)
        record['qemu_exit']=process.wait(timeout=15)
    except BaseException as exc:
        record['error']=repr(exc)
        if process.poll() is None:process.kill()
        record['qemu_exit']=process.wait(timeout=15)
record['wall_seconds']=time.monotonic()-started
qmp.unlink(missing_ok=True)
time.sleep(3);record['after']=devices()
record['needs_host_reboot']=record['after'][DEVICES[0]]['vendor']=='0xffff'
if record['needs_host_reboot']:(LOG/'GPU_NEEDS_HOST_REBOOT').write_text('GPU vendor is 0xffff; stop GPU work.\n')
text=boot.read_text(errors='replace')
record['probe_pass']='L1_RM_PROBE_PASS' in text and 'L1_RM_CONTEXT cpl=0 mm=none' in text
record['qwen_pass']='L1_QWEN_PASS cases=5 tokens=320 cpl=0 mm=none' in text
record['gate']=gate
record['resources_pass']='L1_REPLAY_RESOURCES_PASS' in text
record['replay_pass']='L1_REPLAY_PERSISTENT_PASS' in text
record['kernel_ready']='MODELOS_READY' in text
record['pass']=record[{'probe':'probe_pass','resources':'resources_pass','replay':'replay_pass','qwen':'qwen_pass'}[gate]] and record['kernel_ready'] and record['qemu_exit']==0
record['classification']={'probe':'kernel-only GPU/RM initialization prerequisite; no cubin replay','resources':'kernel-only direct RM resource mapping/channel validation; no cubin launch','replay':'kernel-only persistent cubin launch and checked request','qwen':'kernel-only persistent Qwen3-0.6B GPU decode versus CPU reference'}[gate]
base='l1-modelos-probe' if gate=='probe' else 'l1-'+gate
if TAG:base+='-'+TAG
record['resource_trace_sha256']=hashlib.sha256((Path('/workspaces/repository/serve/gpu-l1/resource-trace.json')).read_bytes()).hexdigest()
(REPORT/(base+'-result.json')).write_text(json.dumps(record,indent=2)+'\n')
(REPORT/(base+'.log')).write_text(text)
(archive/'boot.log').write_text(text)
(archive/'result.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record,indent=2),flush=True)
raise SystemExit(0 if record['pass'] else 1)
