#!/usr/bin/env python3
"""Queue one serial QMD-flag diagnostic; release shared GPU between guests."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import statistics
import subprocess
import sys
import time

BASE=Path('/workspaces/gpu');HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
STOP=Path('/workspaces/logs/gpu-serve/GPU_NEEDS_HOST_REBOOT')

def save(path,data):
    tmp=path.with_suffix('.next');tmp.write_text(json.dumps(data,indent=2)+'\n');tmp.replace(path)

def vendor():
    with Path('/sys/bus/pci/devices/0000:02:00.0/config').open('rb')as f:
        return int.from_bytes(f.read(2),'little')

def health(job,mode):
    script=job/'health.sh'
    script.write_text('set -eu\n/usr/bin/nvidia-smi\n'+shlex.quote('/workspaces/venvs/perf-sglang/bin/python')+' -c '+shlex.quote('import torch; x=torch.ones(1024,device="cuda"); assert x.sum().item()==1024; torch.cuda.synchronize(); print("GPU_HEALTH_OK")')+'\n')
    name=job.name+'-'+mode+'-health'
    rc=subprocess.run([sys.executable,str(HERE/'guest.py'),name,str(script)]).returncode
    run=BASE/'runs'/name
    health_result=json.loads((run/'guest.json').read_text())
    if rc and health_result.get('error'):
        raise RuntimeError('Health guest setup failed: '+str(health_result['error']))
    if rc or 'GPU_HEALTH_OK'not in(run/'console.log').read_text(errors='replace'):
        STOP.parent.mkdir(parents=True,exist_ok=True);STOP.write_text('Failed stock CUDA health guest '+str(run)+'\n')
        raise RuntimeError('Failed stock health guest '+str(run))

def worker(job):
    config=json.loads((job/'job.json').read_text());root=Path(config['image']);original=Path(config['original'])
    result=dict(pass_=False,diagnostic=True,variants=[],boundary='Legacy 4-vCPU/24GiB ModelOS CPL0 mm=none, Qwen3-0.6B BF16 tuned captured kernels; 128/128 B1/B16; complete warm text HTTP/SSE requests including external tokenizer/detokenizer; original worker scoped token/text gates. Not plan-v2 final setup; no OS-speedup claim.')
    try:
        for mode in ['original','metadata','data','all']:
            result['stage']='CPU-only payload patch '+mode;save(job/'running.json',result)
            subprocess.run([sys.executable,str(HERE/'patch-image.py'),str(original),str(root),'--census',config['census'],'--mode',mode],check=True)
            with Path('/workspaces/gpu.lock').open('a')as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                if vendor()!=0x10de:raise RuntimeError('Unexpected config-space vendor '+hex(vendor()))
                result['stage']='ModelOS QMD diagnostic '+mode;save(job/'running.json',result)
                command=['/workspaces/venvs/perf-sglang/bin/python',str(REPO/'serve/gpu-l1/production/run.py'),'--root',str(root),'--batches','1','16','--shape','128/128','--gate-shape','--repeats','3']
                with (job/(mode+'.log')).open('wb')as log:
                    proc=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                    try:rc=proc.wait(timeout=240)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid,signal.SIGTERM)
                        try:proc.wait(timeout=10)
                        except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
                        rc=-1
                if vendor()==0xffff:
                    STOP.parent.mkdir(parents=True,exist_ok=True);STOP.write_text('GPU vendor 0xffff after QMD diagnostic '+str(job)+' '+mode+'\n')
                    raise RuntimeError('GPU vendor 0xffff; last mode '+mode)
                files=sorted(root.glob('run-*/result.json'))
                data=json.loads(files[-1].read_text())if files else{}
                console=files[-1].with_name('boot.log').read_text(errors='replace')if files and files[-1].with_name('boot.log').exists()else''
                qualified=rc==0 and bool(data.get('pass'))
                row=dict(mode=mode,qualified=qualified,returncode=rc,result=str(files[-1])if files else None,gate_tokens=data.get('gate_tokens'),error=data.get('error'),accounting=data.get('accounting',[]),rates=[])
                if qualified:
                    samples={}
                    for sample in data['samples']:
                        samples.setdefault(sample['batch_size'],[]).append(sample['full_tokens_per_second'])
                    row['rates']=[dict(batch=b,tok_s=statistics.median(v),ms_step=b*1000/statistics.median(v))for b,v in samples.items()]
                result['variants'].append(row);save(job/'running.json',result)
                if not qualified or 'NVRM: Xid'in console:health(job,mode)
                if mode=='original' and not qualified:raise RuntimeError('Unchanged payload control failed; do not interpret candidate timings')
            # Shared reservation ends here, including on numerical rejection.
        result.update(pass_=True,stage='QMD flag diagnostics complete; defaults unchanged')
    except BaseException as error:result['error']=repr(error)
    finally:save(job/'done.json',result)
    return 0 if result['pass_']else 1

p=argparse.ArgumentParser();p.add_argument('name');p.add_argument('--worker',action='store_true');p.add_argument('--image',type=Path);p.add_argument('--original',type=Path);p.add_argument('--census',type=Path);a=p.parse_args()
if a.worker:raise SystemExit(worker(BASE/'jobs'/a.name))
assert a.name and '/'not in a.name and a.name not in('.','..')
assert a.image and a.original and a.census
with (BASE/'queue.lock').open('a')as guard:
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    job=BASE/'jobs'/a.name;job.mkdir(parents=True,exist_ok=False)
    source=job/'source';source.mkdir()
    archive=subprocess.Popen(['git','archive','HEAD','serve'],cwd=REPO,stdout=subprocess.PIPE)
    subprocess.run(['tar','-xf','-','-C',str(source)],stdin=archive.stdout,check=True);archive.stdout.close();assert archive.wait()==0
    shutil.copytree(HERE,source/'serve/gpu',dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copyfile(a.census,job/'census.json')
    save(job/'job.json',dict(image=str(a.image.resolve()),original=str(a.original.resolve()),census=str(job/'census.json')))
    with(job/'worker.log').open('wb')as log:
        proc=subprocess.Popen([sys.executable,str(source/'serve/gpu/ablate.py'),a.name,'--worker'],stdout=log,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=(guard.fileno(),))
    (job/'pid').write_text(str(proc.pid)+'\n')
    Path('/workspaces/.agent-state/lanes/gpu.wait').write_text(str(job/'done.json')+'\n')
    print(json.dumps(dict(pid=proc.pid,end_marker=str(job/'done.json'))))
