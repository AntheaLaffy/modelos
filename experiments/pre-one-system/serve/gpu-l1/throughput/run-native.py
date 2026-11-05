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

GATE=os.environ.get('L1_GATE','probe')
TCP=GATE=='tcp'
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
      '-nodefaults','-display','none','-serial','stdio','-no-reboot','-monitor','none',
      '-qmp',f'unix:{qmp},server=on,wait=off','-kernel',str(image),
      '-append','console=ttyS0,115200 earlyprintk=serial,ttyS0,115200 printk.time=1 panic=-1 keep_bootcon']
if not TCP:args+=['-net','none']
if GATE in ('qwen','tcp','graph-qwen','launch-bench','parallel'):
    weights=Path('/workspaces/models/qwen3-0.6b/qwen3-bf16.bin')
    assert hashlib.sha256(weights.read_bytes()).hexdigest()=='15f274d4434191168c6f15fa249181aec8691cec378ae066e9e8843a9b171efb'
    args += ['-device',f'loader,file={weights},addr={PHYSICAL:#x},force-raw=on']
    args[args.index('-append')+1]+=f' memmap=1165316K${PHYSICAL:#x} l1_weights_phys={PHYSICAL:#x} l1_gpu_bias={GPU_BIAS:#x} l1_streams={STREAMS}'
if TCP:
    model_path=BUILD/'model.json'
    if not model_path.exists():model_path=Path('/workspaces/build/gpu-serve/throughput/long/model.json')
    model=json.loads(model_path.read_text())
    for overlay in model['overlays']:
        if overlay['offset']==0:continue # Native upload patches the GPU header; no overlapping ROM images.
        assert hashlib.sha256(Path(overlay['file']).read_bytes()).hexdigest()==overlay['sha256']
        args+=['-device',f"loader,file={overlay['file']},addr={PHYSICAL+overlay['offset']:#x},force-raw=on"]
    with socket.socket() as probe:
        probe.bind(('127.0.0.1',0));port=probe.getsockname()[1]
    args+=['-netdev',f'user,id=n0,restrict=on,hostfwd=tcp:127.0.0.1:{port}-:7373','-device','virtio-net-pci,netdev=n0']
    args[args.index('-append')+1]+=' ip=10.0.2.15::10.0.2.2:255.255.255.0:modelos:eth0:off'
if GATE=='optim':args[args.index('-append')+1]+=' l1_streams=2'
if GATE=='launch-bench':args[args.index('-append')+1]+=' l1_launch_mode=bench l1_launch_memory='+os.environ.get('L1_COMMAND_MEMORY','system')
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
client_snapshot=archive/'client';client_snapshot.mkdir()
client_hashes={}
for name in ['bench.py','gateway.py','protocol.py','protocol-source.json']:
    data=(Path('/workspaces/repository/serve/gpu-l1/throughput')/name).read_bytes()
    (client_snapshot/name).write_bytes(data);client_hashes[name]=hashlib.sha256(data).hexdigest()

gate=GATE
assert gate in ('probe','resources','replay','qwen','tcp','graph','graph-qwen','launch-bench','optim','parallel')
record={'classification':'kernel-only GPU/RM initialization prerequisite; no cubin replay',
        'client_source_sha256':client_hashes,'mode':mode,'guest_mib':MEMORY,'vcpus':VCPUS,'streams':STREAMS,'weights_physical':PHYSICAL,'gpu_bias':GPU_BIAS,'archive':str(archive),'before':before,'command':args,'image_sha256':hashlib.sha256(image.read_bytes()).hexdigest()}
boot=LOG/'modelos-l1-probe.log'
record['controller_script_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
record['linux_pressure_before']={p.name:p.read_text() for p in Path('/proc/pressure').glob('*')}
started=time.monotonic()
with boot.open('w',buffering=1) as log:
    log.write('L1_KERNEL_QEMU '+json.dumps(args)+'\n')
    process=subprocess.Popen(args,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
    try:
        if TCP:
            (BUILD/'vm.json').write_text(json.dumps(dict(pid=process.pid,host='127.0.0.1',port=port,qmp=str(qmp),image_sha256=record['image_sha256']))+'\n')
            deadline=time.monotonic()+300
            while time.monotonic()<deadline and process.poll() is None:
                text=boot.read_text(errors='replace')
                if 'SERVE_READY port=7373' in text or 'Kernel panic' in text:break
                time.sleep(.2)
            assert 'SERVE_READY port=7373' in boot.read_text(errors='replace'),'TCP service did not start'
            python='/workspaces/venvs/perf-sglang/bin/python'
            result_path=REPORT/('l1-throughput-tcp-'+(TAG or 'quick')+'-acceptance.json')
            with (archive/'client.log').open('w') as output:
                record['tcp_client_exit']=subprocess.run([python,str(client_snapshot/'bench.py'),*(['--full-matrix'] if os.environ.get('L1_FULL_MATRIX')=='1' else []),'--port',str(port),'--out',str(result_path)],stdout=output,stderr=subprocess.STDOUT,timeout=int(os.environ.get('L1_TIMEOUT','7000'))).returncode
            record['tcp_drain_exit']=0 if record['tcp_client_exit']==0 else 1
            if result_path.exists():shutil.copyfile(result_path,archive/'acceptance.json')
            shutil.copyfile(archive/'client.log',REPORT/('l1-throughput-tcp-'+(TAG or 'quick')+'-client.log'))
        else:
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
record['linux_pressure_after']={p.name:p.read_text() for p in Path('/proc/pressure').glob('*')}
qmp.unlink(missing_ok=True)
time.sleep(3);record['after']=devices()
record['needs_host_reboot']=record['after'][DEVICES[0]]['vendor']=='0xffff'
if record['needs_host_reboot']:(LOG/'GPU_NEEDS_HOST_REBOOT').write_text('GPU vendor is 0xffff; stop GPU work.\n')
text=boot.read_text(errors='replace')
record['probe_pass']='L1_RM_PROBE_PASS' in text and 'L1_RM_CONTEXT cpl=0 mm=none' in text
record['qwen_pass']='L1_QWEN_PASS cases=5 tokens=320 cpl=0 mm=none' in text
record['parallel_pass']='L1_PARALLEL_PASS modes=2 cases=5 tokens_per_mode=320 cpl=0 mm=none' in text
record['optim_pass']='L1_OPTIM_PASS tensor=1 flash=1 paged=1 multistream=1 cpl=0 mm=none' in text
record['launch_bench_pass']='L1_LAUNCH_BENCH_PASS modes=4 samples=120 position=32 identical_arithmetic=1 cpl=0 mm=none' in text
record['graph_qwen_pass']='L1_GRAPH_QWEN_PASS cases=5 tokens=320 steps=441 cpl=0 mm=none no_libcuda=1' in text
record['graph_pass']='L1_GRAPH_PASS launches=3 nodes=3 words=96 cpl=0 mm=none no_libcuda=1' in text
record['tcp_pass']=TCP and record.get('tcp_client_exit')==0 and record.get('tcp_drain_exit')==0 and 'L1_GPU_TCP_DRAIN release=1 owners=0 graph=1 no_libcuda=1' in text and 'L1_RM_FREE status=0x00000000 tcp_drain=1' in text
record['gate']=gate
record['resources_pass']='L1_REPLAY_RESOURCES_PASS' in text
record['replay_pass']='L1_REPLAY_PERSISTENT_PASS' in text
record['kernel_ready']='MODELOS_READY' in text
record['pass']=record[{'probe':'probe_pass','resources':'resources_pass','replay':'replay_pass','qwen':'qwen_pass','tcp':'tcp_pass','graph':'graph_pass','graph-qwen':'graph_qwen_pass','parallel':'parallel_pass','optim':'optim_pass','launch-bench':'launch_bench_pass'}[gate]] and record['kernel_ready'] and record['qemu_exit']==0
record['classification']={'probe':'kernel-only GPU/RM initialization prerequisite; no cubin replay','resources':'kernel-only direct RM resource mapping/channel validation; no cubin launch','replay':'kernel-only persistent cubin launch and checked request','qwen':'kernel-only persistent Qwen3-0.6B GPU decode versus CPU reference','tcp':'kernel-only in-guest TCP requests served through the replayed Qwen GPU launch plan','graph':'recorded CUDA graph nodes replayed by native QMD dependencies','graph-qwen':'recorded three-node Qwen decode graph replayed through native RM bring-up','parallel':'multi-CTA multi-warp Qwen decode graph versus cooperative persistent queue','optim':'native tensor core, online attention, kernel paged KV and concurrent channels','launch-bench':'matched same-arithmetic fixed-position decode launch benchmark'}[gate]
base='l1-throughput-'+gate
if TAG:base+='-'+TAG
record['controller_resource_trace_sha256']=hashlib.sha256((Path('/workspaces/repository/serve/gpu-l1/resource-trace.json')).read_bytes()).hexdigest()
if (BUILD/'resource-trace.json').exists():record['build_resource_trace_sha256']=hashlib.sha256((BUILD/'resource-trace.json').read_bytes()).hexdigest()
if (BUILD/'metadata.json').exists():record['build_metadata']=json.loads((BUILD/'metadata.json').read_text())
(REPORT/(base+'-result.json')).write_text(json.dumps(record,indent=2)+'\n')
(REPORT/(base+'.log')).write_text(text)
(archive/'boot.log').write_text(text)
(archive/'result.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record,indent=2),flush=True)
raise SystemExit(0 if record['pass'] else 1)
