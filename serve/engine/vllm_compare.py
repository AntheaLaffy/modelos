"""Matched vLLM graph-coverage baseline, using SGLang's HTTP load generator."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import time

import aiohttp

p=argparse.ArgumentParser()
p.add_argument('--out',type=Path,required=True)
p.add_argument('--reference',type=Path,required=True)
a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
repo=Path('/workspaces/repository');model='/workspaces/models/qwen3-0.6b/hf'
vpy='/workspaces/venvs/perf-vllm/bin/python';spy='/workspaces/venvs/perf-sglang/bin/python'
sizes=[1,4,16,32,64,128]
cmd=[vpy,'-m','vllm.entrypoints.openai.api_server','--model',model,
     '--host','127.0.0.1','--port','8000','--dtype','bfloat16',
     '--max-model-len','8192','--max-num-seqs','128','--max-num-batched-tokens','8192',
     '--gpu-memory-utilization','.85','--compilation-config',json.dumps({
         'cudagraph_capture_sizes':sizes,'max_cudagraph_capture_size':128})]

async def main():
    result={'engine':'stock vLLM0.32.0','server_command':cmd,'qualified':False,
            'boundary':'SGLang own per-request OpenAI HTTP, includes tokenization, Linux4vCPU24GiB615.78.08',
            'rates':[]}
    env=os.environ.copy();env['PYTHONPATH']='';env['VLLM_SERVER_DEV_MODE']='1'
    env['VLLM_NO_USAGE_STATS']='1';env['VLLM_CACHE_ROOT']='/workspaces/engine/cache/vllm'
    env['TORCHINDUCTOR_CACHE_DIR']='/workspaces/engine/cache/vllm-inductor'
    client_env=env.copy()
    for key in ['LD_LIBRARY_PATH','PATH']:
        client_env[key]=client_env.get(key,'').replace('/perf-vllm/','/perf-sglang/')
    cases=json.loads((repo/'docs/minimal-serve/reference.json').read_text())['cases']
    cases+=[json.loads((repo/'docs/gpu-serve/l1-parallel-128-reference.json').read_text())['cases'][0]]
    oracle={k:v for k,v in json.loads(a.reference.read_text()).items()if k.startswith('64/')}
    with (a.out/'server.log').open('w')as log:
        server=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=600))as session:
                began=time.monotonic()
                while True:
                    if server.poll()is not None:raise RuntimeError('vLLM startup failed; private server.log')
                    try:
                        async with session.get('http://127.0.0.1:8000/health',timeout=aiohttp.ClientTimeout(total=2))as r:
                            if r.status==200:break
                    except(aiohttp.ClientError,asyncio.TimeoutError):pass
                    if time.monotonic()-began>1500:raise RuntimeError('vLLM startup timeout')
                    await asyncio.sleep(1)
                gates=[]
                for repeat in range(2):
                    async with session.post('http://127.0.0.1:8000/reset_prefix_cache')as r:
                        assert r.status==200,await r.text()
                    gate={}
                    for index,c in enumerate(cases):
                        output=64 if index<5 else 128
                        body={'model':model,'prompt':[c['input_ids']]*64,'temperature':0,
                              'max_tokens':output,'ignore_eos':True,'return_token_ids':True,'seed':0}
                        async with session.post('http://127.0.0.1:8000/v1/completions',json=body)as r:
                            data=await r.json();assert r.status==200,data
                        choices=sorted(data['choices'],key=lambda x:x['index'])
                        ids=[x['token_ids']for x in choices]
                        assert len(ids)==64 and all(len(x)==output for x in ids)
                        gate[f'64/{index}']=ids
                    gates.append(gate)
                    (a.out/f'gate-repeat{repeat}.json').write_text(json.dumps(gate)+'\n')
                own_matches=sum(x==y for k,rows in gates[0].items()for row,ref in zip(rows,gates[1][k])for x,y in zip(row,ref))
                (a.out/'gate.json').write_text(json.dumps(gates[0])+'\n')
                matched=sum(x==y for k,rows in gates[0].items()for row,ref in zip(rows,oracle[k])for x,y in zip(row,ref))
                result.update(checked_tokens=28672,matched_tokens=matched,
                              stock_token_equality=gates[0]==oracle,qualified=gates[0]==oracle and gates[0]==gates[1],
                              own_bf16_repeat_tokens=28672,own_bf16_repeat_matches=own_matches,
                              informational_only=not(gates[0]==oracle and gates[0]==gates[1]))
                print('VLLM_GATE',matched,28672,'own_repeat_matches',own_matches,flush=True)
            rows=[]
            for repeat in range(4):
                path=a.out/f'bench-64-128-128-{repeat}.jsonl'
                args=[spy,'-m','sglang.bench_serving','--backend','vllm','--host','127.0.0.1',
                      '--port','8000','--model',model,'--dataset-name','random',
                      '--dataset-path','/workspaces/engine/data/ShareGPT.json','--random-input-len','128',
                      '--random-output-len','128','--random-range-ratio','1','--num-prompts','128',
                      '--max-concurrency','64','--seed',str(57+repeat),'--flush-cache',
                      '--disable-tqdm','--output-file',str(path)]
                with path.with_suffix('.log').open('w')as output:
                    subprocess.run(args,env=client_env,stdout=output,stderr=subprocess.STDOUT,check=True)
                data=json.loads(path.read_text().splitlines()[-1])
                assert data['completed']==128 and data['total_output_tokens']==16384
                if repeat:rows.append(data)
            rate=statistics.median(r['output_throughput']for r in rows)
            result['rates']=[{'batch':64,'input':128,'output':128,'tok_s':rate,'repeats':rows}]
            print('VLLM_EXTERNAL_RATE',rate,'sglang_token_exact',result['qualified'],flush=True)
        finally:
            (a.out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
            if server.poll()is None:
                os.killpg(server.pid,signal.SIGTERM)
                try:server.wait(timeout=20)
                except subprocess.TimeoutExpired:os.killpg(server.pid,signal.SIGKILL);server.wait()

asyncio.run(main())
