#!/usr/bin/env python3
"""One owned extraction/measurement guest under the shared GPU lock."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

BASE=Path('/workspaces/kernels')
REPO=Path(__file__).resolve().parents[2]
DEVICES=('0000:02:00.0','0000:02:00.1','0000:00:0d.0','0000:00:0d.2')
STOP=Path('/workspaces/logs/gpu-serve/GPU_NEEDS_HOST_REBOOT')

def devices():
    result={}
    for d in DEVICES:
        root=Path('/sys/bus/pci/devices')/d
        # sysfs/vendor remains cached as 0x10de after config space disappears.
        with (root/'config').open('rb')as config:value=config.read(2)
        result[d]=dict(vendor='0x%04x'%int.from_bytes(value,'little')if len(value)==2 else'unavailable',driver=(root/'driver').resolve().name)
    return result

def mark_guest(run,activity):
    path=Path('/workspaces/serve/last-guest.json')
    path.write_text(json.dumps(dict(run=str(run),activity=activity,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))+'\n')

def stop_gpu(run,activity):
    phase=Path(run)/'phase'
    STOP.parent.mkdir(parents=True,exist_ok=True)
    STOP.write_text(json.dumps(dict(reason='actual PCI config vendor 0xffff; stop GPU work',run=str(run),activity=activity,phase=phase.read_text().strip()if phase.exists()else None,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))+'\n')

def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['capture','measure','fixture','compose','compose-prefill','compose-batch','reference','measure-graph','image'])
    p.add_argument('batch',nargs='?',type=int,choices=[1,4,16],default=1)
    p.add_argument('source_run',nargs='?',type=Path)
    a=p.parse_args()
    before=devices()
    assert not STOP.exists() and before[DEVICES[0]]['vendor']=='0x10de',before
    assert all(x['driver']=='vfio-pci' for x in before.values()),before
    run=BASE/(time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())+'-'+a.mode)
    run.mkdir(parents=True,exist_ok=False)
    for name in (() if a.mode in ('compose','compose-prefill','compose-batch','reference','measure-graph','image') else ('bench.py','metrics.py')):
        shutil.copyfile(REPO/'serve/perf'/name,run/name)
    venv=Path('/workspaces/venvs/perf-sglang')
    cuda=venv/'lib/python3.12/site-packages/nvidia/cu13'
    toolkit=Path('/workspaces/build/perf/cuda/nvidia/cu13')
    assert toolkit.is_dir(),toolkit
    job=f'''set -euo pipefail
ulimit -c 0
export PATH={toolkit}/bin:{venv}/bin:/usr/bin:/bin
export LD_LIBRARY_PATH={cuda}/lib:{venv}/lib/python3.12/site-packages/torch/lib:/usr/lib
export CUDA_HOME={toolkit}
export HOME=/workspaces/build/perf/home-sglang
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 MAX_JOBS=4
export MODELOS_BENCH_SOURCE={run}
cd {REPO}
exec {venv}/bin/python serve/kernels/experiment.py {a.mode} {run}
'''
    if a.mode in ('compose','compose-prefill','compose-batch'):
        job=job[:job.index('exec ')] + f'export MODELOS_KERNEL_CAPTURE={run} LD_PRELOAD={BASE}/capture.so\nexec {venv}/bin/python serve/kernels/{a.mode}.py {run} {str(a.batch) if a.mode=='compose-batch' else ''}\n'
        (run/'phase').write_text('startup')
    if a.mode=='compose-batch':
        job=job.replace('exec '+str(venv)+'/bin/python serve/kernels/compose-batch.py',str(venv)+'/bin/python serve/kernels/compose-batch.py')
        job+=f'exec {venv}/bin/python serve/kernels/sglang-reference.py {run}\n'
    if a.mode=='reference':
        assert a.source_run and a.source_run.is_dir()
        job=job[:job.index('exec ')]+f'exec {venv}/bin/python serve/kernels/sglang-reference.py {a.source_run} {run}\n'
    if a.mode=='measure-graph':
        assert a.source_run and a.source_run.is_dir()
        job=job[:job.index('exec ')]+f'exec {venv}/bin/python serve/kernels/measure-graph.py {run} {a.source_run}\n'
    if a.mode=='image':
        assert a.source_run and a.source_run.is_dir()
        job=job[:job.index('exec ')]+f'exec {venv}/bin/python serve/kernels/image.py capture {run} {a.source_run}\n'
    if a.mode=='fixture':
        job=job[:job.index('exec ')] + f'export L1_TRACE_DEVICE={run}/events.bin L1_TRACE_DELTA=1 LD_PRELOAD={BASE}/recorder.so\nexec {venv}/bin/python serve/kernels/stock-fixture.py {run}\n'
        (run/'events.bin').touch()
    (BASE/'job.sh').write_text(job)
    (run/'job.sh').write_text(job)
    shutil.copyfile('/usr/share/OVMF/OVMF_VARS_4M.fd',run/'vars.fd')
    cmd=['qemu-system-x86_64','-machine','q35,accel=kvm','-cpu','host,host-phys-bits=on',
         '-global','q35-pcihost.pci-hole64-size=128G','-smp','4','-m','24576',
         '-nodefaults','-display','none','-serial','stdio','-no-reboot','-monitor','none','-net','none',
         '-kernel','/boot/vmlinuz-6.12.113+deb13-amd64','-initrd',str(BASE/'init.cpio.gz'),
         '-append','console=ttyS0 panic=-1 efi=noruntime',
         '-virtfs','local,path=/workspaces/build/perf/root,mount_tag=perfroot,security_model=none,readonly=on',
         '-virtfs','local,path=/workspaces,mount_tag=workspace,security_model=none',
         '-virtfs',f'local,path={BASE},mount_tag=perflocal,security_model=none',
         '-drive','if=pflash,format=raw,unit=0,file=/usr/share/OVMF/OVMF_CODE_4M.fd,readonly=on',
         '-drive',f'if=pflash,format=raw,unit=1,file={run}/vars.fd']
    for d in DEVICES:
        cmd+=['-device','vfio-pci,host='+d]
    manifest={'command':cmd,'before':before,'job':job,'init_sha256':sha(BASE/'init.cpio.gz'),
              'capture_library_sha256':sha(BASE/'capture.so') if a.mode in ('capture','compose','compose-prefill','compose-batch') else None,
              'benchmark_source_sha256':{name:sha(run/name) for name in (() if a.mode in ('compose','compose-prefill','compose-batch','reference','measure-graph','image') else ('bench.py','metrics.py'))},
              'checkpoint_sha256':{p.name:sha(p) for p in Path('/workspaces/models/qwen3-0.6b/hf').glob('*.safetensors')},
              'revision':subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),
              'source_sha256':{x.name:sha(x) for x in (REPO/'serve/kernels').glob('*') if x.is_file()},
              'boundary':'stock Linux 6.12.113 / NVIDIA 615.78.08, 4 vCPU, 24 GiB; not ModelOS'}
    print('KERNEL_GUEST_START',run,flush=True)
    try:
        with (run/'console.log').open('wb') as f:
            guest=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
            try:
                manifest['qemu_exit']=guest.wait(timeout=3600)
            except BaseException:
                guest.kill();guest.wait();raise
    finally:
        manifest['after']=devices()
        if manifest['after'][DEVICES[0]]['vendor']=='0xffff':
            STOP.write_text('GPU vendor 0xffff after kernel extraction; stop GPU work.\n')
        manifest['console_sha256']=sha(run/'console.log')
        manifest['pass']=manifest.get('qemu_exit')==0 and 'PERF_JOB_EXIT=0' in (run/'console.log').read_text(errors='replace') and before==manifest['after']
        (run/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        print('KERNEL_GUEST_END',run,manifest['pass'],manifest['after'],flush=True)
    raise SystemExit(0 if manifest['pass'] else 1)

if __name__=='__main__':
    main()
