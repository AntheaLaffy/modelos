#!/usr/bin/env python3
"""One frozen lane job, real config-space health checks, failure end marker."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

BASE=Path('/workspaces/gpu')
HERE=Path(__file__).resolve().parent

def vendor():
    with Path('/sys/bus/pci/devices/0000:02:00.0/config').open('rb') as f:
        return '0x%04x'%int.from_bytes(f.read(2),'little')

def execute(job):
    result={'pass_':False,'stage':'queued'}
    try:
        with Path('/workspaces/gpu.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            assert vendor()=='0x10de', 'GPU config-space vendor '+vendor()
            result['stage']='diagnostic stock Linux; shared plan-v2 launcher; no complete-request result'
            (job/'running.json').write_text(json.dumps(result))
            command=[sys.executable,str(HERE/'guest.py'),job.name,str(job/'job.sh')]
            done=subprocess.run(command)
            run=BASE/'runs'/job.name
            console=(run/'console.log').read_text(errors='replace')
            result.update(guest=str(run),vendor_after=vendor(),returncode=done.returncode)
            # A recoverable Xid is diagnosed with a stock health guest. Never
            # interpret cached sysfs vendor as physical configuration state.
            if vendor()=='0xffff':
                raise RuntimeError('GPU config-space 0xffff after '+str(run))
            if done.returncode or 'NVRM: Xid' in console:
                health=job/'health.sh'
                health.write_text('set -eu\n/usr/bin/nvidia-smi\n'+shlex.quote('/workspaces/venvs/perf-sglang/bin/python')+' -c '+shlex.quote('import torch; x=torch.ones(1024,device="cuda"); assert x.sum().item()==1024; torch.cuda.synchronize(); print("GPU_HEALTH_OK")')+'\n')
                checked=subprocess.run([sys.executable,str(HERE/'guest.py'),job.name+'-health',str(health)])
                health_run=BASE/'runs'/(job.name+'-health')
                healthy=checked.returncode==0 and 'GPU_HEALTH_OK' in (health_run/'console.log').read_text(errors='replace')
                result.update(health_guest=str(health_run),healthy=healthy)
                health_result=json.loads((health_run/'guest.json').read_text())
                if not healthy and health_result.get('error'):
                    raise RuntimeError('Stock health setup failed: '+str(health_result['error']))
                if not healthy:
                    Path('/workspaces/logs/gpu-serve/GPU_NEEDS_HOST_REBOOT').write_text('Failed stock health guest '+str(health_run)+' after '+str(run)+'\n')
                    raise RuntimeError('Stock health guest failed: '+str(health_run))
            assert done.returncode==0, 'Experiment failed; stock health guest passed'
            assert (job/'measure/ramp.json').is_file(), 'No ramp result'
            if (job/'job.sh').read_text().find('--counter')>=0:
                assert (job/'measure/ramp-ncu.csv').is_file(), 'No NCU result'
            result.update(pass_=True,stage='diagnostic complete; see job.sh for timing or counter scope')
    except BaseException as error:
        result['error']=repr(error)
    finally:
        (job/'done.json').write_text(json.dumps(result,indent=2)+'\n')
    return 0 if result['pass_'] else 1

p=argparse.ArgumentParser()
p.add_argument('name')
p.add_argument('--worker',action='store_true')
p.add_argument('--counters-from',type=Path)
a=p.parse_args()
if a.worker:
    raise SystemExit(execute(BASE/'jobs'/a.name))
assert a.name and '/' not in a.name and a.name not in ('.','..')
BASE.mkdir(exist_ok=True)
with (BASE/'queue.lock').open('a') as guard:
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    job=BASE/'jobs'/a.name
    job.mkdir(parents=True,exist_ok=False)
    source=job/'source';source.mkdir()
    archive=subprocess.Popen(['git','archive','HEAD','serve'],cwd=HERE.parents[1],stdout=subprocess.PIPE)
    subprocess.run(['tar','-xf','-','-C',str(source)],stdin=archive.stdout,check=True);archive.stdout.close();assert archive.wait()==0
    code=source/'serve/gpu'
    shutil.copytree(HERE,code,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
    # Preserve the existing kernel source verbatim; no replacement kernel.
    original=HERE.parent/'perf/2x-stream.py'
    (code/'existing_stream.py').write_text(original.read_text().split('parser = argparse.ArgumentParser()')[0])
    env=dict(PATH='/workspaces/build/perf/cuda/nvidia/cu13/bin:/workspaces/venvs/perf-sglang/bin:/usr/bin:/bin',
        LD_LIBRARY_PATH='/workspaces/venvs/perf-sglang/lib/python3.12/site-packages/nvidia/cu13/lib:/workspaces/venvs/perf-sglang/lib/python3.12/site-packages/torch/lib:/usr/lib',
        HOME=str(BASE/'home'),HF_HUB_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1',
        CUDA_HOME='/workspaces/build/perf/cuda/nvidia/cu13',TRITON_CACHE_DIR=str(BASE/'cache/triton'),OMP_NUM_THREADS='4',PYTHONUNBUFFERED='1')
    (BASE/'home').mkdir(exist_ok=True)
    script='set -euo pipefail\nulimit -c 0\n'+''.join('export '+k+'='+shlex.quote(v)+'\n' for k,v in env.items())
    args=['/workspaces/venvs/perf-sglang/bin/python',str(code/'ramp.py'),'--out',str(job/'measure')]
    if a.counters_from:
        (job/'measure').mkdir()
        shutil.copyfile(a.counters_from/'ramp.json',job/'measure/ramp.json')
        script+=shlex.join(args+['--trace'])+'\n'
        ncu='/workspaces/build/perf/ncu/opt/nvidia/nsight-compute/2026.3.1/ncu'
        script+=shlex.join([ncu,'--query-metrics'])+' > '+shlex.quote(str(job/'measure/available-metrics.txt'))+'\n'
        metrics='dram__bytes_op_read.sum,dram__bytes_op_write.sum,lts__t_sectors_op_read.sum,lts__t_sector_op_read_hit_rate.pct,gpu__time_duration.sum'
        script+=shlex.join([ncu,'--target-processes','all','--profile-from-start','off','--replay-mode','application','--graph-profiling','node','--clock-control','none','--cache-control','none','--metrics',metrics,'--csv','--log-file',str(job/'measure/ramp-ncu.csv'),*args,'--counter'])+'\n'
    else:
        script+=shlex.join(args)+'\n'
    (job/'job.sh').write_text(script)
    with (job/'worker.log').open('wb') as log:
        proc=subprocess.Popen([sys.executable,str(code/'enqueue.py'),a.name,'--worker'],stdout=log,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=(guard.fileno(),))
    (job/'pid').write_text(str(proc.pid)+'\n')
    Path('/workspaces/.agent-state/lanes/gpu.wait').write_text(str(job/'done.json')+'\n')
    print(json.dumps(dict(pid=proc.pid,end_marker=str(job/'done.json'))))
