#!/usr/bin/env python3
"""Complete-request production comparison of the opt-in source fusion.

Use the shared launcher/baseline command and existing SGLang text/SSE client.
One lane job; each guest has its own short GPU hold. This is diagnostic until
quiet-host final orchestration and ModelOS serving features are complete.
"""
import argparse
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time
import traceback

BASE=Path('/workspaces/gpu');HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
PYTHON='/workspaces/venvs/perf-sglang/bin/python'
def save(path,data):
    tmp=path.with_suffix('.next');tmp.write_text(json.dumps(data,indent=2)+'\n');tmp.replace(path)

def client(job,repeat,variant):
    os.sched_setaffinity(0,{20,21,22,23})
    sys.path.insert(0,str(REPO/'serve/gpu-l1/production'))
    from boundary import measure
    import requests
    cases=json.loads((job/'corpus.json').read_text())[repeat*16:(repeat+1)*16]
    for case in cases:case.pop('references',None)
    base='http://10.0.2.15:8000';out=job/f'{variant}-{repeat}';out.mkdir(exist_ok=True)
    reference=job/f'reference-{repeat}.json'
    if variant=='fusion':
        qualified=json.loads(reference.read_text())
        assert [c['input_ids']for c in qualified]==[c['input_ids']for c in cases]
        cases=qualified
    # Warm the original worker, then flush its prefix cache before oracle and
    # timed requests. Candidate checks exactly the original best-flag vectors.
    requests.get(base+'/flush_cache',timeout=30).raise_for_status()
    row,outputs=measure(base,cases,128,128,out/'warmup.jsonl',variant+'-warm')
    if variant=='best':
        for c,ids,text in zip(cases,outputs,row['output_texts']):c.update(output_ids=ids,output_text=text)
        save(reference,cases)
    requests.get(base+'/flush_cache',timeout=30).raise_for_status()
    measured,_=measure(base,cases,128,128,out/'timed.jsonl',variant+'-complete-text')
    assert measured['exact_streams']==16
    result=dict(pass_=True,variant=variant,repeat=repeat,batch=16,input_len=128,output_len=128,gate_tokens=2048,
        latency_s=measured['latency'],tok_s=measured['full_tokens_per_second'],ms_step=measured['latency']*1000/128,
        boundary=measured['boundary'],fresh_unique_prompt_ids=[c['case_id']for c in cases])
    save(out/'result.json',result);print('GPU_FUSION_TEXT',json.dumps(result),flush=True)

def worker(job):
    config=json.loads((job/'job.json').read_text());result=dict(pass_=False,diagnostic=True,runs=[],
        boundary='Shared plan-v2 small guest; Qwen3-0.6B BF16,128/128 B16, warm complete text HTTP/SSE TCP with server tokenization/detokenization. Existing SGLang one_batch_server client. Best-flag production SGLang versus opt-in QK/RoPE+KV fusion;5 interleaved runs, unique prompts, prefix flushed; cold start excluded. Not quiet-host final tables; no Rust/Linux attribution or ModelOS gain.')
    try:
        for repeat in range(5):
            for variant in ['best','fusion']:
                deadline=time.monotonic()+900
                while True:
                    lock=Path('/workspaces/gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
                    owners=subprocess.run(['fuser','/dev/vfio/14'],stdout=subprocess.PIPE,stderr=subprocess.DEVNULL).stdout.decode().strip()
                    if not owners:break
                    lock.close();result['stage']='waiting for existing VFIO owner '+owners;save(job/'running.json',result)
                    assert time.monotonic()<deadline,'VFIO remains owned: '+owners;time.sleep(2)
                with lock:
                    name=job.name+f'-{variant}-{repeat}';script=job/f'{variant}-{repeat}.sh';stop=job/f'stop-{variant}-{repeat}'
                    result['stage']=f'complete text requests {variant} repeat{repeat}';save(job/'running.json',result)
                    with(job/f'{variant}-{repeat}.guest.log').open('wb')as log:
                        vm=subprocess.Popen([sys.executable,str(HERE/'guest.py'),name,str(script)],stdout=log,stderr=subprocess.STDOUT)
                        error=None
                        try:
                            from urllib.request import build_opener,ProxyHandler
                            from urllib.error import URLError
                            opener=build_opener(ProxyHandler({}))
                            deadline=time.monotonic()+300
                            while True:
                                assert vm.poll()is None,'Stock guest exited before service readiness'
                                try:
                                    with opener.open('http://10.0.2.15:8000/health',timeout=1)as health:
                                        if health.status==200:break
                                except (URLError,OSError,TimeoutError):pass
                                assert time.monotonic()<deadline,'Production readiness timeout'
                                time.sleep(.2)
                            libs='/workspaces/venvs/perf-sglang/lib/python3.12/site-packages'
                            env=dict(os.environ,LD_LIBRARY_PATH=f'{libs}/torch/lib:{libs}/nvidia/cu13/lib:/usr/lib',NO_PROXY='10.0.2.15,127.0.0.1,localhost',no_proxy='10.0.2.15,127.0.0.1,localhost')
                            with(job/f'{variant}-{repeat}.client.log').open('wb')as client_log:
                                checked=subprocess.run([PYTHON,str(HERE/'fusion-http.py'),job.name,'--client','--repeat',str(repeat),'--variant',variant],stdout=client_log,stderr=subprocess.STDOUT,env=env)
                            assert checked.returncode==0,'Client/token gate failed; see owned client log'
                        except BaseException as e:error=e
                        finally:
                            stop.write_text('complete\n')
                            try:rc=vm.wait(timeout=30)
                            except subprocess.TimeoutExpired:
                                vm.terminate();rc=vm.wait(timeout=20)
                        guest=json.loads((BASE/'runs'/name/'guest.json').read_text())
                        console=BASE/'runs'/name/'eval-boot.log'
                        if console.exists()and 'NVRM: Xid'in console.read_text(errors='replace'):
                            health=job/'health.sh'
                            health.write_text('set -eu\n/workspaces/venvs/perf-sglang/bin/python -c '+shlex.quote('import torch; x=torch.ones(1024,device="cuda"); assert x.sum().item()==1024; torch.cuda.synchronize(); print("GPU_HEALTH_OK")')+'\n')
                            health_name=name+'-health'
                            hr=subprocess.run([sys.executable,str(HERE/'guest.py'),health_name,str(health)]).returncode
                            checked=json.loads((BASE/'runs'/health_name/'guest.json').read_text())
                            if hr and not checked.get('error'):
                                Path('/workspaces/logs/gpu-serve/GPU_NEEDS_HOST_REBOOT').write_text('Failed stock health guest '+str(BASE/'runs'/health_name)+'\n')
                            assert hr==0,('Stock health guest failed',checked.get('error'))
                        if error is not None:
                            result['cleanup_guest']=dict(returncode=rc,guest_error=guest.get('error'))
                            raise error
                        assert rc==0 and guest['pass_'],('Guest failed',guest.get('error'))
                    measured=json.loads((job/f'{variant}-{repeat}/result.json').read_text())
                    result['runs'].append(measured);save(job/'running.json',result)
        import statistics
        result['summary']={}
        for variant in ['best','fusion']:
            rows=[r for r in result['runs']if r['variant']==variant];rates=[r['tok_s']for r in rows]
            result['summary'][variant]=dict(median_tok_s=statistics.median(rates),min_tok_s=min(rates),max_tok_s=max(rates),ms_step=16000/statistics.median(rates),exact_timed_tokens=sum(r['gate_tokens']for r in rows))
        result.update(pass_=True,stage='complete text pair finished; source/image defaults unchanged')
    except BaseException as e:result.update(error=repr(e),traceback=traceback.format_exc())
    finally:save(job/'done.json',result)
    return 0 if result['pass_']else 1

p=argparse.ArgumentParser();p.add_argument('name');p.add_argument('--worker',action='store_true');p.add_argument('--client',action='store_true');p.add_argument('--repeat',type=int);p.add_argument('--variant',choices=['best','fusion']);p.add_argument('--engine-source',type=Path);a=p.parse_args()
if a.client:client(BASE/'jobs'/a.name,a.repeat,a.variant);raise SystemExit(0)
if a.worker:raise SystemExit(worker(BASE/'jobs'/a.name))
assert a.name and '/'not in a.name and a.name not in('.','..')and a.engine_source
with(BASE/'queue.lock').open('a')as guard:
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB);job=BASE/'jobs'/a.name;job.mkdir(parents=True,exist_ok=False)
    source=job/'source';source.mkdir()
    archive=subprocess.Popen(['git','archive','HEAD','serve'],cwd=REPO,stdout=subprocess.PIPE)
    subprocess.run(['tar','-xf','-','-C',str(source)],stdin=archive.stdout,check=True);archive.stdout.close();assert archive.wait()==0
    shutil.copytree(HERE,source/'serve/gpu',dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
    engine=job/'engine';shutil.copytree(a.engine_source,engine,ignore=shutil.ignore_patterns('__pycache__'))
    fusion=source/'serve/gpu/fuse-qk-kv.py'
    subprocess.run([sys.executable,str(fusion),str(engine/'qknorm_rope_stock_fma.cuh'),str(engine/'qknorm_rope_paged_kv.cuh')],check=True)
    hook=engine/'sitecustomize.py'
    assert 'GPU_FUSED_QK_HEADER'not in hook.read_text(),'Supply the original accepted startup source'
    with hook.open('a')as f:f.write('\nif os.environ.get("GPU_FUSED_QK_HEADER"):\n import runpy\n runpy.run_path('+repr(str(fusion))+')["install"]()\n')
    cases=[];seen=set()
    with Path('/workspaces/serve/eval-corpus-r1/cases.jsonl').open()as corpus:
        for line in corpus:
            row=json.loads(line)
            if row['shape']!='128/128' or row['text']in seen:continue
            assert len(row['input_ids'])==128
            cases.append(row);seen.add(row['text'])
            if len(cases)==80:break
    assert len(cases)==80;save(job/'corpus.json',cases)
    spec=importlib.util.spec_from_file_location('frozen_production_commands',source/'serve/eval/baselines.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    cache=BASE/'cache/http'
    for name in ['home','tmp','triton','inductor']:(cache/name).mkdir(parents=True,exist_ok=True)
    argv,env=mod.command('sglang-best','/workspaces/models/qwen3-0.6b/hf',cache,engine,batch=16)
    for repeat in range(5):
        for variant in ['best','fusion']:
            actual=dict(env)
            if variant=='fusion':actual['GPU_FUSED_QK_HEADER']=str(engine/'qknorm_rope_paged_kv.cuh')
            script='set -euo pipefail\nulimit -c 0\nunset GPU_FUSED_QK_HEADER\n'+''.join('export '+k+'='+shlex.quote(v)+'\n'for k,v in actual.items())
            script+='setsid '+shlex.join(argv)+' &\nserver=$!\n'
            script+='trap \'kill -TERM -- -"$server" 2>/dev/null || true; wait "$server" || true\' EXIT\n'
            script+='while kill -0 "$server" 2>/dev/null; do test ! -f '+shlex.quote(str(job/f'stop-{variant}-{repeat}'))+' || break; sleep 0.1; done\n'
            (job/f'{variant}-{repeat}.sh').write_text(script)
    save(job/'job.json',dict(engine='sglang-best',batch=16,repeats=5,server_command=argv,diagnostic=True))
    with(job/'worker.log').open('wb')as log:
        proc=subprocess.Popen([sys.executable,str(source/'serve/gpu/fusion-http.py'),a.name,'--worker'],stdout=log,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=(guard.fileno(),))
    (job/'pid').write_text(str(proc.pid)+'\n')
    Path('/workspaces/.agent-state/lanes/gpu.wait').write_text(str(job/'done.json')+'\n')
    print(json.dumps(dict(pid=proc.pid,end_marker=str(job/'done.json'))))
