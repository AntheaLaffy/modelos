#!/usr/bin/env python3
"""Native SGLang tuning and counter collection for the quote-56 ledger."""
import argparse
import asyncio
import importlib.metadata as md
import json
import random
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import aiohttp
from bench import MODEL, prompts, request, save

parser=argparse.ArgumentParser()
parser.add_argument('--out',type=Path,required=True)
parser.add_argument('--ncu-child',action='store_true')
args=parser.parse_args()
random.seed(20261103)
__import__('numpy').random.seed(20261103)
mode=os.getenv('PERF_2X_MODE','tune')
config=os.getenv('PERF_2X_CONFIG','triton')
precision=os.getenv('PERF_PRECISION','bf16')
api=os.getenv('PERF_2X_API','openai')
root=Path.cwd()
reference=args.out.parent/f'2x-reference-{precision}-{api}.json'
cases=[(128,128,b) for b in (1,4,16,64)]
cases += [(p,o,b) for p,o in [(64,1),(512,1),(1024,1),(2048,4),(4096,1)] for b in (1,4)]


def key(p,o,b):return f'{p}-{o}-b{b}'


async def control(session,path,body=None):
    async with session.post('http://127.0.0.1:8000/'+path,json=body) as response:
        text=await response.text()
        if response.status!=200:raise RuntimeError(f'{path}: {response.status} {text[:1000]}')
        try:return json.loads(text)
        except json.JSONDecodeError:return text


async def cohort(session,p,o,b,fixed_ids=None):
    # Flush happens outside the timed region. Same fixed inputs across engines,
    # configurations and repeats; native radix caching is enabled, empty initially.
    await control(session,'flush_cache')
    ids=fixed_ids if fixed_ids is not None else prompts(b,p)
    start=time.monotonic()
    if api=='openai':
        rows=await asyncio.gather(*(request(session,x,o,'sglang',start) for x in ids))
    else:
        payload={'input_ids':ids,'sampling_params':{'temperature':0,'max_new_tokens':o,'ignore_eos':True},'stream':True}
        tokens=[[] for _ in ids];first=[None]*b;times=[[] for _ in ids];counts=[[] for _ in ids]
        async with session.post('http://127.0.0.1:8000/generate',json=payload) as response:
            assert response.status==200,await response.text()
            async for line in response.content:
                if not line.startswith(b'data: '):continue
                raw=line[6:].strip()
                if raw==b'[DONE]':continue
                item=json.loads(raw);i=item.get('index',0)
                generated=item.get('output_ids') or [];total=item['meta_info']['completion_tokens']
                previous=len(tokens[i]);stamp=time.monotonic()
                if len(generated)==total:tokens[i]=generated
                elif len(generated)==total-previous:tokens[i]+=generated
                else:raise RuntimeError(f'Cannot establish native token-ID semantics: {item}')
                if total>previous:
                    if first[i] is None:first[i]=stamp
                    times[i].append(stamp);counts[i].append(total-previous)
        done=time.monotonic()
        rows=[{'output_ids':ts,'output_tokens':len(ts),'error':None,'sent':start,'done':done,
               'ttft_seconds':first[i]-start if first[i] is not None else None,
               'stream_event_times':times[i],'stream_event_token_counts':counts[i],
               'exact_single_token_events':all(c==1 for c in counts[i]),
               'itl_seconds':[y-x for x,y in zip(times[i],times[i][1:])] if all(c==1 for c in counts[i]) else []}
              for i,ts in enumerate(tokens)]
    elapsed=time.monotonic()-start
    assert all(not r['error'] and r['output_tokens']==o and len(r['output_ids'])==o for r in rows),rows
    return {'shape':[p,o],'batch':b,'input_ids':ids,'records':rows,'elapsed_seconds':elapsed,
            'output_tokens_per_second':b*o/elapsed,'prompt_tokens_per_second':b*p/elapsed}


async def run():
    command=[sys.executable,'-m','sglang.launch_server','--model-path',MODEL,
             '--served-model-name','perf','--host','127.0.0.1','--port','8000',
             '--dtype','bfloat16','--context-length','8192','--mem-fraction-static','0.85',
             '--max-running-requests','128','--chunked-prefill-size','8192','--enable-metrics']
    if config in ('triton','compile','no_overlap'):command+=['--attention-backend','triton']
    elif config=='flashinfer':command+=['--attention-backend','flashinfer']
    elif config=='xqa':command+=['--decode-attention-backend','trtllm_mha','--page-size','64']
    if config=='compile':command+=['--enable-torch-compile']
    if config=='no_overlap':command+=['--disable-overlap-schedule']
    if mode=='ncu':command+=['--decode-log-interval','1']
    save(args.out/'server-command.json',command)
    save(args.out/'launch-command.json',command)
    env=dict(os.environ)
    env['SGLANG_TORCH_PROFILER_DIR']=str(args.out/'profile')
    with (args.out/'server.log').open('w') as log:
        process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env=env)
        try:
            async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(force_close=True),
                                            timeout=aiohttp.ClientTimeout(total=1800)) as session:
                while True:
                    if process.poll() is not None:raise RuntimeError(f'SGLang exited {process.returncode}')
                    try:
                        async with session.get('http://127.0.0.1:8000/health',timeout=aiohttp.ClientTimeout(total=2)) as r:
                            if r.status==200:break
                    except (aiohttp.ClientError,asyncio.TimeoutError):pass
                    await asyncio.sleep(1)
                async with session.get('http://127.0.0.1:8000/get_server_info') as r:
                    save(args.out/'server-info.json',await r.json())
                canonical=json.loads(reference.read_text()) if reference.exists() else {}
                if not canonical:
                    assert mode=='tune' and config=='triton','Run BF16/NVFP4 Triton canonical reference first'
                short_checks=[]
                for index,case in enumerate(json.loads((root/'docs/minimal-serve/reference.json').read_text())['cases']):
                    gate=await cohort(session,len(case['input_ids']),64,1,[case['input_ids']])
                    tokens=gate['records'][0]['output_ids'];label=f'short-{index}'
                    if label not in canonical:
                        assert mode=='tune' and config=='triton','Missing stock SGLang short-stream reference'
                        canonical[label]={'input_ids':[case['input_ids']],'output_ids':[tokens]};save(reference,canonical)
                    short_checks.append({'case':index,'equal':tokens==canonical[label]['output_ids'][0],'output_ids':tokens})
                short_gate=all(x['equal'] for x in short_checks)
                save(args.out/'short-stream-gate.json',{'all_equal':short_gate,'precision':precision,'cases':short_checks})
                if mode=='tune' and not short_gate:
                    print('TOKEN_GATE_FAILED: no throughput samples admitted',flush=True)
                    return
                rows=[];counter_order=[]
                for p,o,b in cases:
                    label=key(p,o,b)
                    # Warm every exact shape, then an untimed token gate.
                    await cohort(session,p,o,b)
                    gate=await cohort(session,p,o,b)
                    tokens=[r['output_ids'] for r in gate['records']]
                    if label not in canonical:
                        assert mode=='tune' and config=='triton','Missing canonical shape; preserve failed reference run'
                        canonical[label]={'input_ids':gate['input_ids'],'output_ids':tokens,
                                          'reference_engine':'SGLang 0.5.23 / Triton; same precision, shape and TCP client'}
                        save(reference,canonical)
                    expected=canonical[label]
                    assert gate['input_ids']==expected['input_ids']
                    matches=[x==y for x,y in zip(tokens,expected['output_ids'])]
                    save(args.out/(label+'-gate.json'),{'input_ids':gate['input_ids'],'output_ids':tokens,
                         'equal_sequences':sum(matches),'sequences':b,'pass':all(matches) and short_gate,
                         'reference':str(reference),'boundary':'Untimed gate before rate samples; SGLang canonical, not BF16-vs-FP32 quality'})
                    if mode=='tune' and not all(matches):
                        print('TOKEN_GATE_FAILED',label,flush=True)
                        continue
                    if mode=='ncu':
                        if b==64:continue # Requested counter matrix is B1/B4/B16.
                        await control(session,'flush_cache')
                        body={'activities':['CUDA_PROFILER'],'profile_id':label,
                              'output_dir':str(args.out/'profile')}
                        if o>4:
                            # Native SGLang capture: one prefill range and one decode
                            # forward range, separated by its stage profiler.
                            body.update(profile_by_stage=True,num_steps=1)
                        start_reply=await control(session,'start_profile',body)
                        native={'input_ids':prompts(b,p),'sampling_params':{
                            'temperature':0,'max_new_tokens':3 if o>4 else o,'ignore_eos':True},
                            'return_logprob':False,'stream':False}
                        result=await control(session,'generate',native)
                        answers=result if isinstance(result,list) else [result]
                        native_tokens=[r.get('output_ids') for r in answers]
                        native_gate=len(answers)==b and all(
                            got==expected_ids[:len(got)] and len(got)==native['sampling_params']['max_new_tokens']
                            for got,expected_ids in zip(native_tokens,expected['output_ids']) if got is not None)
                        native_gate=native_gate and all(x is not None for x in native_tokens)
                        if o<=4:stop_reply=await control(session,'stop_profile')
                        else:stop_reply='native automatic stop after one forward per stage'
                        save(args.out/(label+'-counter-request.json'),{'shape':[p,o],'batch':b,
                             'start':start_reply,'stop':stop_reply,'request':native,'response':result,
                             'native_exact_token_gate':native_gate,
                             'boundary':'NCU ranges, not headline throughput; decode request emits three tokens; prefill output=4 includes three decode steps'})
                        counter_order.extend([{'case':label,'phase':phase} for phase in (
                            ['prefill','decode'] if o>4 else ['whole-prefill-heavy-request'])])
                        save(args.out/'2x-counter-order.json',counter_order)
                        print('COUNTER_CASE',label,flush=True)
                    else:
                        for repeat in range(3):
                            if api=='native':
                                from sglang.benchmark.one_batch_server import run_one_case
                                from transformers import AutoTokenizer
                                output_file=args.out/'sglang-official.jsonl'
                                official=run_one_case('http://127.0.0.1:8000',b,p,o,temperature=0,
                                    ignore_eos=True,return_logprob=False,stream_interval=1,
                                    input_len_step_percentage=0,run_name=label,
                                    result_filename=str(output_file),
                                    tokenizer=AutoTokenizer.from_pretrained(MODEL,local_files_only=True),
                                    cache_hit_rate=0,backend='sglang',dataset_name='random-ids')
                                result=json.loads(output_file.read_text().splitlines()[-1])
                                result.update(latency=official.latency,last_ttft=official.last_ttft)
                                rows.append({'shape':[p,o],'batch':b,'repeat':repeat,
                                    'config':config,'precision':precision,
                                    'exact_token_gate':short_gate and all(matches),
                                    'official_result':result})
                                save(args.out/'2x-official-metrics.json',rows)
                                continue
                            row=await cohort(session,p,o,b)
                            row.update(repeat=repeat,config=config,precision=precision,
                                       exact_token_gate=short_gate and all(matches) and all(r['output_ids']==e for r,e in zip(row['records'],expected['output_ids'])))
                            rows.append(row);save(args.out/'2x-metrics.json',rows)
                        print('TUNING_CASE',label,'gate',all(matches),flush=True)
        finally:
            if process.poll() is None:
                os.killpg(process.pid,signal.SIGTERM)
                try:process.wait(timeout=60)
                except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait()


versions={}
for name in ('torch','sglang','triton','transformers','flashinfer-python'):
    try:versions[name]=md.version(name)
    except md.PackageNotFoundError:versions[name]=None
save(args.out/'2x-boundary.json',{'machine':'g485 / modelos-vfio / RTX 5090 VFIO',
    'date_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'versions':versions,
    'mode':mode,'config':config,'precision':precision,'model':MODEL,'api':api,
    'transport':'Streaming HTTP/SSE over loopback TCP; pretokenized input IDs; native text detokenization; complete cohort through response drain; '+('one native HTTP batch' if api=='native' else 'one OpenAI HTTP request per sequence'),
    'cache':'Engine warm, radix cache enabled but flushed before each cohort outside timing',
    'gate':'All output IDs exactly equal the same-precision SGLang/Triton reference for this shape/batch; each timed request also checked',
    'repeats':3,'nvidia_smi':subprocess.run(['nvidia-smi','-q'],capture_output=True,text=True).stdout})
if mode=='ncu' and not args.ncu_child:
    ncu='/workspaces/build/perf/ncu/opt/nvidia/nsight-compute/2026.3.1/ncu'
    command=[ncu,'--target-processes','all','--replay-mode','app-range',
             '--clock-control','none','--cache-control','none',
             '--metrics','dram__bytes_op_read.sum,dram__bytes_op_write.sum,gpu__time_duration.sum',
             '--csv','--log-file',str(args.out/'sglang-ncu.csv'),
             sys.executable,__file__,'--out',str(args.out),'--ncu-child']
    save(args.out/'ncu-command.json',command)
    subprocess.run(command,check=True)
else:
    asyncio.run(run())
