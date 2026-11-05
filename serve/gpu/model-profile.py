#!/usr/bin/env python3
"""Queue per-class timing/traffic diagnostics of the accepted production kernels."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time

BASE=Path('/workspaces/gpu');HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
def save(path,value):
    tmp=path.with_suffix('.next');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)

def execute(job):
    result=dict(pass_=False,diagnostic=True,batches=[],boundary='Shared plan-v2 small guest; accepted tuned SGLang0.5.23 Qwen3-0.6B BF16, CUDA Graph 128/128 B1/B4/B16. Normal CUPTI 127 decode steps versus independent NCU at context193, cache-control none. No TCP or new token qualification; not a final complete-request result.')
    try:
        config=json.loads((job/'job.json').read_text())
        if config.get('experiment') in ('boundary','fusion'):
            result['boundary']='Diagnostic shared plan-v2 small guest; tuned Qwen3-0.6B BF16 production decode graph plus existing ATen assert(true) dispatches or CUDA graph empty nodes. No HTTP. Full feedback tokens checked against unchanged worker; timing only the model graph, not complete requests.'
        phases=['boundary','fusion']if config.get('experiment')=='fusion'else[config.get('experiment','profile')]
        for batch,phase in [(b,p)for b in config['batches']for p in phases]:
            result['stage']='GPU diagnostic B'+str(batch);save(job/'running.json',result)
            # A stale/misbehaving external owner can hold VFIO without flock.
            # Never interrupt it or start another guest against that device.
            deadline=time.monotonic()+900
            while True:
                reservation=Path('/workspaces/gpu.lock').open('a')
                fcntl.flock(reservation,fcntl.LOCK_EX)
                owners=subprocess.run(['fuser','/dev/vfio/14'],stdout=subprocess.PIPE,stderr=subprocess.DEVNULL).stdout.decode().strip()
                if not owners:break
                reservation.close()
                result['stage']='waiting for existing VFIO owner '+owners;save(job/'running.json',result)
                if time.monotonic()>deadline:raise RuntimeError('VFIO remains owned outside this lane: '+owners)
                time.sleep(2)
            with reservation as lock:
                name=job.name+'-b'+str(batch)+('-fusion'if phase=='fusion'else'')
                rc=subprocess.run([sys.executable,str(HERE/'guest.py'),name,str(job/('b'+str(batch)+('-fusion'if phase=='fusion'else'')+'.sh'))]).returncode
                run=BASE/'runs'/name
                guest=json.loads((run/'guest.json').read_text())
                result['batches'].append(dict(batch=batch,phase=phase,pass_=rc==0,guest=str(run),error=guest.get('error')))
                if rc==0 and phase in ('boundary','fusion'):
                    measured=json.loads((job/('b'+str(batch))/('fusion-cost.json'if phase=='fusion'else'boundary-cost.json')).read_text())
                    assert measured['pass_'],'Boundary diagnostic did not pass'
                if rc:
                    if not guest.get('error'):
                        # A driver/job failure, not a host setup exception.
                        health=job/'health.sh';health.write_text('set -eu\n/workspaces/venvs/perf-sglang/bin/python -c '+shlex.quote('import torch; x=torch.ones(1024,device="cuda"); assert x.sum().item()==1024; torch.cuda.synchronize(); print("GPU_HEALTH_OK")')+'\n')
                        hr=subprocess.run([sys.executable,str(HERE/'guest.py'),name+'-health',str(health)]).returncode
                        health_result=json.loads((BASE/'runs'/(name+'-health')/'guest.json').read_text())
                        if hr and not health_result.get('error'):
                            stop=Path('/workspaces/logs/gpu-serve/GPU_NEEDS_HOST_REBOOT');stop.parent.mkdir(parents=True,exist_ok=True);stop.write_text('Failed stock health guest '+name+'-health\n')
                    raise RuntimeError('B'+str(batch)+' diagnostic failed; inspect owned guest result')
        result.update(pass_=True,stage='diagnostic capture complete; CPU join pending')
    except BaseException as error:result['error']=repr(error)
    finally:save(job/'done.json',result)
    return 0 if result['pass_']else 1

p=argparse.ArgumentParser();p.add_argument('name');p.add_argument('--worker',action='store_true');p.add_argument('--batches',nargs='+',type=int,choices=[1,4,16],default=[1,4,16]);p.add_argument('--engine-source',type=Path);p.add_argument('--experiment',choices=['profile','boundary','fusion'],default='profile');a=p.parse_args()
if a.worker:raise SystemExit(execute(BASE/'jobs'/a.name))
assert a.name and '/'not in a.name and a.name not in ('.','..')
with (BASE/'queue.lock').open('a')as guard:
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    job=BASE/'jobs'/a.name;job.mkdir(parents=True,exist_ok=False)
    source=job/'source';source.mkdir()
    archive=subprocess.Popen(['git','archive','HEAD','serve'],cwd=REPO,stdout=subprocess.PIPE)
    subprocess.run(['tar','-xf','-','-C',str(source)],stdin=archive.stdout,check=True);archive.stdout.close();assert archive.wait()==0
    shutil.copytree(HERE,source/'serve/gpu',dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
    save(job/'job.json',dict(batches=a.batches,experiment=a.experiment))
    code=job/'engine';code.mkdir()
    if a.engine_source:
        shutil.copytree(a.engine_source,code,dirs_exist_ok=True)
    else:
        for file in ['sitecustomize.py','account_step.py']:shutil.copyfile(REPO/'serve/engine'/file,code/file)
        shutil.copyfile('/workspaces/engine/runs/sg-qkvwarp-b16-suite/qknorm_rope_stock_fma.cuh',code/'qknorm_rope_stock_fma.cuh')
        # Freeze the existing input fixture instead of importing a dirty checkout.
        reference=json.loads(Path('/workspaces/repository/docs/gpu-serve/l1-parallel-128-reference.json').read_text())['cases'][0]['input_ids']
        assert len(reference)==128
        (code/'input.json').write_text(json.dumps(reference))
        script=(code/'account_step.py').read_text()
        script=script.replace("json.loads(Path('/workspaces/repository/docs/gpu-serve/l1-parallel-128-reference.json').read_text())['cases'][0]['input_ids']", "json.loads(Path(__file__).with_name('input.json').read_text())")
        (code/'account_step.py').write_text(script)
    env=dict(PATH='/workspaces/build/perf/cuda/nvidia/cu13/bin:/workspaces/venvs/perf-sglang/bin:/usr/bin:/bin',LD_LIBRARY_PATH='/workspaces/venvs/perf-sglang/lib/python3.12/site-packages/nvidia/cu13/lib:/workspaces/venvs/perf-sglang/lib/python3.12/site-packages/torch/lib:/usr/lib',HOME=str(BASE/'home'),HF_HOME='/workspaces/engine/home/.cache/huggingface',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',CUDA_HOME='/workspaces/build/perf/cuda/nvidia/cu13',OMP_NUM_THREADS='8',MAX_JOBS='4',TOKENIZERS_PARALLELISM='false',ENGINE_MM='triton-b16-exhaustive',ENGINE_ROW_WARP='1',ENGINE_PREFILL_GATE='1',ENGINE_WARP_B4='o',ENGINE_QKV_WARP='1',ENGINE_QK_STOCK_FMA='1',ENGINE_QK_HEADER=str(code/'qknorm_rope_stock_fma.cuh'),PYTHONPATH=str(code)+':/workspaces/engine/vendor/cutedsl',TORCHINDUCTOR_CACHE_DIR='/workspaces/engine/cache/inductor',TRITON_CACHE_DIR='/workspaces/engine/cache/triton')
    ncu='/workspaces/build/perf/ncu/opt/nvidia/nsight-compute/2026.3.1/ncu'
    for batch in a.batches:
        out=job/('b'+str(batch));out.mkdir()
        args=['/workspaces/venvs/perf-sglang/bin/python',str(code/'account_step.py'),'--model-path','/workspaces/models/qwen3-0.6b/hf','--dtype','bfloat16','--context-length','8192','--mem-fraction-static','0.85','--max-running-requests','128','--chunked-prefill-size','8192','--attention-backend','triton','--triton-attention-num-kv-splits','2','--cuda-graph-bs-decode','1','4','16','64','--batch-size',str(batch),'--input-len','128','--output-len','128','--profile','--profile-stage','decode']
        timing=args+['--profile-activities','CPU','GPU','--profile-start-step','0','--profile-steps','127','--profile-prefix',str(out/'kineto'),'--result-filename',str(out/'timing.jsonl')]
        counters=args+['--profile-activities','CUDA_PROFILER','--profile-start-step','64','--profile-steps','1','--result-filename',str(out/'counter.jsonl')]
        metrics='dram__bytes_op_read.sum,dram__bytes_op_write.sum,lts__t_sectors_op_read.sum,lts__t_sector_op_read_hit_rate.pct,gpu__time_duration.sum'
        command='set -euo pipefail\nulimit -c 0\n'+''.join('export '+k+'='+shlex.quote(v)+'\n'for k,v in env.items())
        command+=shlex.join(timing)+'\n'+shlex.join([ncu,'--target-processes','all','--profile-from-start','off','--replay-mode','application','--graph-profiling','node','--clock-control','none','--cache-control','none','--metrics',metrics,'--csv','--log-file',str(out/'nodes.csv'),*counters])+'\n'
        if a.experiment in ('boundary','fusion'):
            boundary_args=list(args)
            boundary_args[1]=str(source/'serve/gpu/boundary-cost.py')
            boundary_args.remove('--profile')
            boundary_args+=['--result-filename',str(out/'harness-result.jsonl')]
            command='set -euo pipefail\nulimit -c 0\n'+''.join('export '+k+'='+shlex.quote(v)+'\n'for k,v in env.items())
            command+='export GPU_BOUNDARY_OUT='+shlex.quote(str(out))+' GPU_REFERENCE_INPUT='+shlex.quote(str(code/'input.json'))+'\n'
            command+=shlex.join(boundary_args)+'\n'
        (job/('b'+str(batch)+'.sh')).write_text(command)
        if a.experiment=='fusion':
            fusion=source/'serve/gpu/fuse-qk-kv.py'
            subprocess.run([sys.executable,str(fusion),str(code/'qknorm_rope_stock_fma.cuh'),str(code/'qknorm_rope_paged_kv.cuh')],check=True)
            # The existing startup hook executes first and keeps accepted GEMMs,
            # RoPE arithmetic and prefill. This hook changes decode fusion only.
            hook=code/'sitecustomize.py'
            if 'GPU_FUSED_QK_HEADER'not in hook.read_text():
                with hook.open('a')as f:
                    f.write('\nif os.environ.get("GPU_FUSED_QK_HEADER"):\n import runpy\n runpy.run_path('+repr(str(fusion))+')["install"]()\n')
            fused_command=command.replace(str(source/'serve/gpu/boundary-cost.py'),str(source/'serve/gpu/fusion-cost.py'))
            fused_command=fused_command.replace('ulimit -c 0\n','ulimit -c 0\nexport GPU_FUSED_QK_HEADER='+shlex.quote(str(code/'qknorm_rope_paged_kv.cuh'))+'\n')
            (job/('b'+str(batch)+'-fusion.sh')).write_text(fused_command)
    with(job/'worker.log').open('wb')as log:
        proc=subprocess.Popen([sys.executable,str(source/'serve/gpu/model-profile.py'),a.name,'--worker'],stdout=log,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=(guard.fileno(),))
    (job/'pid').write_text(str(proc.pid)+'\n')
    Path('/workspaces/.agent-state/lanes/gpu.wait').write_text(str(job/'done.json')+'\n')
    print(json.dumps(dict(pid=proc.pid,end_marker=str(job/'done.json'))))
