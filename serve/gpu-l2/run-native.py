#!/usr/bin/env python3
"""Run the fixed cubin or Qwen DPS gate. Invoke via run-native.sh for GPU locking."""
import hashlib
import os
import json
from pathlib import Path
import socket
import shutil
import subprocess
import time

GATE=os.environ.get('L2_GATE','replay');assert GATE in ('replay','dps')
BASE=Path(os.environ.get('L2_NATIVE_BASE','/workspaces/l2/reproduce'))
BUILD=BASE/'build'
MEMORY=int(os.environ.get('L1_GUEST_MIB','8192'))
assert 512<=MEMORY<=32768
VCPUS=int(os.environ.get('L1_VCPUS','4'));assert 1<=VCPUS<=4
PHYSICAL=int(os.environ.get('L1_WEIGHTS_PHYS','0x100000000'),0)
GPU_BIAS=int(os.environ.get('L1_GPU_BIAS','0'),0)
TAG=os.environ.get('L1_RUN_TAG','')
assert not TAG or all(c.isalnum() or c in '-_' for c in TAG)
LOG=BASE/'logs';LOG.mkdir(parents=True,exist_ok=True)
REPORT=Path('/workspaces/traces/l2/native');REPORT.mkdir(parents=True,exist_ok=True)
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

assert TAG, 'unique run tag required'
assert not any((REPORT/f'l1-{kind}-{TAG}-result.json').exists() for kind in ('replay','dps')), 'run tag already used'
assert not (REPORT/TAG/'measurement.json').exists(), 'archive tag already used'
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
if GATE=='dps':
    assert PHYSICAL==0x100000000 and GPU_BIAS==0, 'DPS qualification uses its fixed reserved input range and live GPU mappings'
    dps=Path(os.environ.get('L2_DPS_BASE','/workspaces/l2/dps'));weights=dps/'qwen3-fp16.bin'
    manifest=json.loads((dps/'inputs/manifest.json').read_text())
    with weights.open('rb') as stream:assert hashlib.file_digest(stream,'sha256').hexdigest()==manifest['weights_sha256']
    assert weights.stat().st_size==1192235008
    args += ['-device',f'loader,file={weights},addr={PHYSICAL:#x},force-raw=on']
    args[args.index('-append')+1]+=f' memmap=1164292K${PHYSICAL:#x}'
elif os.environ.get('L1_GATE')=='qwen':
    weights=Path('/workspaces/models/qwen3-0.6b/qwen3-bf16.bin')
    assert hashlib.sha256(weights.read_bytes()).hexdigest()=='15f274d4434191168c6f15fa249181aec8691cec378ae066e9e8843a9b171efb'
    args += ['-device',f'loader,file={weights},addr={PHYSICAL:#x},force-raw=on']
    args[args.index('-append')+1]+=f' memmap=1164292K${PHYSICAL:#x} l1_weights_phys={PHYSICAL:#x} l1_gpu_bias={GPU_BIAS:#x}'
for device in DEVICES:args+=['-device',f'vfio-pci,host={device}']
assert '-initrd' not in args
mode='uefi' if True else 'bios'
if mode=='uefi':
    firmware=Path('/usr/share/OVMF')
    code=firmware/'OVMF_CODE_4M.fd';variables=BUILD/'probe-vars.fd'
    assert code.exists()
    shutil.copyfile(firmware/'OVMF_VARS_4M.fd',variables)
    args += ['-drive',f'if=pflash,format=raw,unit=0,file={code},readonly=on',
             '-drive',f'if=pflash,format=raw,unit=1,file={variables}']
    args[args.index('-append')+1]+=' efi=noruntime'
archive=Path('/workspaces/traces/l2/native')/('kernel-'+mode+'-'+time.strftime('%Y%m%d-%H%M%S',time.gmtime()))
archive.mkdir(parents=True,exist_ok=False)
gate=GATE
assert gate in ('probe','resources','replay','qwen','dps')
record={'classification':'kernel-only GPU/RM initialization prerequisite; no cubin replay',
        'mode':mode,'guest_mib':MEMORY,'vcpus':VCPUS,'weights_physical':PHYSICAL,'gpu_bias':GPU_BIAS,'archive':str(archive),'before':before,'command':args,'image_sha256':hashlib.sha256(image.read_bytes()).hexdigest()}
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
record['dps_pass']='L1_DPS_PASS cases=6 repeats=4 tokens=1792 requests=24 cpl=0 mm=none no_libcuda=1' in text and 'L1_DPS_BAD' not in text
record['gate']=gate
record['resources_pass']='L1_REPLAY_RESOURCES_PASS' in text
record['replay_pass']='L1_REPLAY_PERSISTENT_PASS' in text
record['kernel_ready']='MODELOS_READY' in text
record['pass']=record[{'probe':'probe_pass','resources':'resources_pass','replay':'replay_pass','qwen':'qwen_pass','dps':'dps_pass'}[gate]] and record['kernel_ready'] and record['qemu_exit']==0
record['cleanup_pass']='L1_RM_FREE status=0x00000000' in text and 'L1_RM_PROBE_FAIL' not in text and 'L1_REPLAY_RETAIN' not in text
record['watchdog_pass']=True if 'L2_WATCHDOG_GPU_COMPLETE' in text else False if 'L2_WATCHDOG_TIMEOUT' in text else None
record['pass']=record['pass'] and record['cleanup_pass'] and record['watchdog_pass'] is not False and not record['needs_host_reboot'] and record['after'][DEVICES[0]]['vendor']=='0x10de' and all(x['driver']=='vfio-pci' for x in record['after'].values())
record['classification']={'probe':'kernel-only GPU/RM initialization prerequisite; no cubin replay','resources':'kernel-only direct RM resource mapping/channel validation; no cubin launch','replay':'kernel-only persistent cubin launch and checked request','qwen':'kernel-only persistent Qwen3-0.6B GPU decode versus CPU reference','dps':'kernel-only reduced-RM optimized Qwen DPS FP16 B1 numerical and cleanup qualification; no TCP or causal performance claim'}[gate]
base='l1-modelos-probe' if gate=='probe' else 'l1-'+gate
if TAG:base+='-'+TAG
record['build_inputs']=json.loads((BUILD/'l2-build-inputs.json').read_text())
(REPORT/(base+'-result.json')).write_text(json.dumps(record,indent=2)+'\n')
(REPORT/(base+'.log')).write_text(text)
(archive/'boot.log').write_text(text)
(archive/'result.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record,indent=2),flush=True)
raise SystemExit(0 if record['pass'] else 1)
