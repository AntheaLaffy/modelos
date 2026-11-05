#!/usr/bin/env python3
"""Original production worker vectors for the input-selected M1 chunk diagnostic.

This is an untimed oracle, not another baseline. Both native variants consume
its complete outputs; no request is selected or excluded by measured responses.
"""
import fcntl,importlib.util,json,os,re,shlex,time
from pathlib import Path
import requests
from production import prepare as prepare_guest

HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1];PYTHON='/workspaces/venvs/perf-sglang/bin/python'
spec=importlib.util.spec_from_file_location('oracle_guest',HERE/'guest.py');launcher=importlib.util.module_from_spec(spec);spec.loader.exec_module(launcher)
def save(path,row):
    temporary=path.with_suffix('.next');temporary.write_text(json.dumps(row)+'\n');temporary.replace(path)

def prepare(job,profile='chunk-b1'):
    run=job/'oracle';run.mkdir()
    for name in ['tmp','home']:(run/name).mkdir()
    # Select genuine ShareGPT inputs before executing the new worker; discard
    # the old output fields, since 512-token prefill now uses 128-token chunks.
    selected=[]
    source=json.loads(Path('/workspaces/serve/m1-http-r1/image-r9/text-reference.json').read_text())
    if profile=='chunk-b1':
        for length in [128,512]:
            rows=[r for r in source if not isinstance(r['input_ids'][0],list)and len(r['input_ids'])==length]
            assert len(rows)>=2
            selected.extend(dict(input_ids=r['input_ids'],text=r['text'],outputs=128,batch=1,input_length=length)for r in rows[:2])
    else:
        assert profile=='buckets-24-48'
        rows=[r for r in source if isinstance(r['input_ids'][0],list)and len(r['input_ids'])==64 and all(len(ids)==128 for ids in r['input_ids'])]
        assert len(rows)>=2
        for batch in[24,48]:
            selected.extend(dict(input_ids=r['input_ids'][:batch],text=r['text'][:batch],outputs=128,batch=batch,input_length=128)for r in rows[:2])
    save(run/'inputs.json',selected)
    save(run/'config.json',dict(profile=profile))
    original=Path('/workspaces/serve/dma-account-r2/config')
    command=json.loads((original/'command.json').read_text());fixture=json.loads((original/'requests.json').read_text())
    command[command.index('--host')+1]='0.0.0.0';command[command.index('--chunked-prefill-size')+1]='128'if profile=='chunk-b1'else'8192'
    index=command.index('--cuda-graph-bs-decode')+1;end=index
    while end<len(command)and not command[end].startswith('--'):end+=1
    command[index:end]=['1']if profile=='chunk-b1'else list(map(str,[1,2,4,8,16,24,32,48,64]));command+=['--disable-chunked-prefix-cache','--skip-server-warmup','--max-total-tokens',str(fixture['family_max_total_tokens'])]
    if profile=='buckets-24-48':
        # Untimed worker oracle only. Sequential text tokenization otherwise
        # admits 1 then B-1, unlike both pretokenized capture and native B.
        # Use the release's existing batch tokenizer; do not patch the worker
        # or change any measured baseline command/kernel selection.
        command+=['--enable-tokenizer-batch-encode']
    env=dict(fixture['environment'],TMPDIR=str(run/'tmp'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',
             CUDA_HOME='/workspaces/build/perf/cuda/nvidia/cu13',PATH='/workspaces/build/perf/cuda/nvidia/cu13/bin:/workspaces/venvs/perf-sglang/bin:/usr/bin:/bin')
    script='set -e\nulimit -c 0\nunset PYTHONPATH LD_PRELOAD\n'+''.join('unset '+k+'\n'for k in os.environ if k.startswith(('ENGINE_','MODELOS_')))
    script+=''.join('export '+k+'='+shlex.quote(v)+'\n'for k,v in env.items())+'exec '+shlex.join(command)+'\n'
    (run/'guest.sh').write_text(script);prepare_guest(run)

def execute(job,images):
    run=job/'oracle';rows=[];profile=json.loads((run/'config.json').read_text())['profile']
    payload=['qemu-system-x86_64','-kernel','/workspaces/serve/toolchain/boot/vmlinuz-6.12.113+deb13-amd64',
             '-initrd',str(run/'init.cpio.gz'),'-append','console=ttyS0 panic=-1 efi=noruntime',
             '-virtfs','local,path=/workspaces/build/perf/root,mount_tag=perfroot,security_model=none,readonly=on',
             '-virtfs','local,path=/workspaces,mount_tag=workspace,security_model=none']
    with Path('/workspaces/gpu.lock').open('a')as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        save(Path('/workspaces/serve/last-guest.json'),dict(run=str(run/'guest'),activity='M1 original SGLang worker text oracle, '+profile,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
        with launcher.launch(payload,run/'guest',profile='small',lock_held=True)as vm:
            base=f'http://{vm.host}:8000';deadline=time.monotonic()+180
            while True:
                assert vm.poll()is None,'Original worker exited; see oracle/guest/eval-boot.log'
                try:
                    if requests.get(base+'/health',timeout=1).status_code==200:break
                except requests.RequestException:pass
                assert time.monotonic()<deadline,'Original worker readiness deadline exceeded';time.sleep(.1)
            vm.verify()
            def request(case):
                requests.post(base+'/flush_cache',timeout=30).raise_for_status()
                log=run/'guest/eval-boot.log';offset=log.stat().st_size
                body=dict(model='perf',prompt=case['text'],max_tokens=128,temperature=0,stream=True,return_token_ids=True,ignore_eos=True)
                batch=case['batch'];ids=[[]for _ in range(batch)];text=['']*batch;finished=[False]*batch;done=False
                with requests.post(base+'/v1/completions',json=body,stream=True,timeout=(5,30))as response:
                    response.raise_for_status()
                    for line in response.iter_lines():
                        if not line.startswith(b'data: '):continue
                        data=line[6:]
                        if data==b'[DONE]':done=True;continue
                        for choice in json.loads(data).get('choices',[]):
                            i=choice['index'];assert 0<=i<batch
                            ids[i].extend(choice.get('token_ids')or[]);text[i]+=choice.get('text')or''
                            finished[i]|=choice.get('finish_reason')is not None
                assert done and all(finished)and all(len(v)==128 for v in ids),'Original worker returned a failed or short stream'
                with log.open('rb')as stream:
                    stream.seek(offset);observed=stream.read().decode(errors='replace')
                prefill=[tuple(map(int,v))for v in re.findall(r'Prefill batch, #new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+)',observed)]
                row=dict(case,output_ids=ids[0]if batch==1 else ids,output_text=text[0]if batch==1 else text)
                with(run/'worker-vectors.jsonl').open('a')as output:output.write(json.dumps(dict(row,prefill_cohorts=prefill))+'\n')
                if profile=='buckets-24-48':assert prefill==[(batch,batch*128,0)],('Original worker prefill cohort mismatch',prefill,batch)
                return row
            for case in json.loads((run/'inputs.json').read_text()):
                row=request(case)
                if profile=='buckets-24-48':
                    repeat=request(case)
                    assert row['output_ids']==repeat['output_ids']and row['output_text']==repeat['output_text'],'Original-worker identical-batch repeatability gate'
                rows.append(row)
    save(run/'reference.json',rows)
    spec=importlib.util.spec_from_file_location('chunk_text_reference',REPO/'serve/gpu-l1/generic/text-reference.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.prepare(Path(images[0]),Path('/workspaces/models/qwen3-0.6b/hf/tokenizer.json'),rows,require_corpus=profile=='chunk-b1',destination=run)
    if profile=='chunk-b1':(job/'reference-corpus.jsonl').write_bytes((run/'diagnostic-corpus.jsonl').read_bytes())
    count=sum(r['batch']for r in rows)
    save(run/'done.json',dict(pass_=True,diagnostic=True,requests=count,tokens=count*128,scope='untimed original-worker text reference; source kernel profile, '+profile))
