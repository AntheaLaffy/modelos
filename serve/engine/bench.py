#!/usr/bin/env python3
"""Temporary SGLang HTTP experiment; stock precision/token oracle, own harness."""
import argparse,asyncio,json,os,signal,statistics,subprocess,sys,time
from pathlib import Path
import aiohttp
p=argparse.ArgumentParser();p.add_argument('--variant',choices=['baseline','triton-b16','triton-b16-kv2','triton-autotune','triton-b16-exhaustive','triton-b16-exhaustive-kv8','triton-high-exhaustive'],required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--reference',type=Path);p.add_argument('--batches',default='16');p.add_argument('--shapes',default='128/128');p.add_argument('--profile',action='store_true');p.add_argument('--row-warp',action='store_true');p.add_argument('--prefill-gate',action='store_true');p.add_argument('--warp-b4',choices=['none','o'],default='none');p.add_argument('--qk-stock-fma',action='store_true');p.add_argument('--qkv-warp',action='store_true');a=p.parse_args();assert not a.qkv_warp or a.row_warp;assert a.warp_b4=='none' or a.row_warp;a.out.mkdir(parents=True,exist_ok=True)
R=Path('/workspaces/repository');model='/workspaces/models/qwen3-0.6b/hf';python=sys.executable
certified_head=os.environ.get('ENGINE_CERTIFIED_HEAD')=='1'
standalone_fp8=os.environ.get('ENGINE_STANDALONE_FP8')=='1'
if certified_head or standalone_fp8:assert a.reference is not None,'Experimental engine requires stock token oracle'
cmd=[python,'-m','sglang.launch_server','--model-path',model,'--host','127.0.0.1','--port','8000','--dtype','bfloat16','--context-length','8192','--mem-fraction-static','0.85','--max-running-requests','128','--chunked-prefill-size','8192','--attention-backend','triton','--cuda-graph-bs-decode','1','4','16','64']
if a.variant in ('triton-b16-kv2','triton-b16-exhaustive'):cmd+=['--triton-attention-num-kv-splits','2']
if os.environ.get('ENGINE_GRAPH_BUCKETS'):
 i=cmd.index('--cuda-graph-bs-decode');buckets=os.environ['ENGINE_GRAPH_BUCKETS']
 cmd=cmd[:i]+([]if buckets=='default'else['--cuda-graph-bs-decode']+buckets.split(','))+cmd[i+5:]
if os.environ.get('ENGINE_GRAPH_MAX'):cmd+=['--cuda-graph-max-bs-decode',os.environ['ENGINE_GRAPH_MAX']]
if os.environ.get('ENGINE_DISABLE_OVERLAP')=='1':cmd+=['--disable-overlap-schedule']
if os.environ.get('ENGINE_STANDALONE_FP8')=='1':
 window=int(os.environ.get('ENGINE_SPEC_TOKENS','5'));assert window>=2
 cmd+=['--speculative-algorithm','STANDALONE','--speculative-draft-model-path',model,
       '--speculative-draft-model-quantization','fp8','--speculative-num-steps',str(window-1),
       '--speculative-eagle-topk','1','--speculative-num-draft-tokens',str(window)]
 if os.environ.get('ENGINE_SPEC_DETERMINISTIC')=='1':cmd+=['--enable-deterministic-inference']
env=os.environ.copy();env['ENGINE_MM']=a.variant;env['ENGINE_ROW_WARP']='1' if a.row_warp else '';env['ENGINE_PREFILL_GATE']='1' if a.prefill_gate else '';env['ENGINE_WARP_B4']=a.warp_b4;env['ENGINE_QKV_WARP']='1' if a.qkv_warp else '';env['ENGINE_QK_STOCK_FMA']='1' if a.qk_stock_fma else '';env['PYTHONPATH']=str(Path(__file__).parent)+(':/workspaces/engine/vendor/cutedsl' if a.row_warp else '');env['TORCHINDUCTOR_CACHE_DIR']='/workspaces/engine/cache/inductor';env['TRITON_CACHE_DIR']='/workspaces/engine/cache/triton'
if a.qk_stock_fma:
 source=Path(sys.prefix)/'lib/python3.12/site-packages/sglang/kernels/jit/csrc/diffusion/qknorm_rope.cuh'
 text=source.read_text()
 add='  const float lhs = __fmul_rn(x_fp32, cos);\n  const float rhs = __fmul_rn(y_fp32, sin);\n  return device::cast<T>(__fadd_rn(lhs, rhs));'
 sub='  const float lhs = __fmul_rn(x_fp32, cos);\n  const float rhs = __fmul_rn(-y_fp32, sin);\n  return device::cast<T>(__fadd_rn(lhs, rhs));'
 assert text.count(add)==text.count(sub)==1
 text=text.replace(add,'  return device::cast<T>(y_fp32 * sin + x_fp32 * cos);').replace(sub,'  return device::cast<T>(x_fp32 * cos - y_fp32 * sin);')
 header=a.out/'qknorm_rope_stock_fma.cuh';header.write_text(text)
 env['ENGINE_QK_HEADER']=str(header)
if certified_head:env['ENGINE_HEAD_STATS']=str(a.out/'head-stats.json')
async def main():
 gate={};result={'variant':a.variant,'server_command':cmd,'row_warp':a.row_warp,'prefill_gate':a.prefill_gate,'warp_b4':a.warp_b4,'qkv_warp':a.qkv_warp,'qk_stock_fma':a.qk_stock_fma,'boundary':'SGLang own HTTP benchmark, BF16, CUDA Graph; stock Linux 4 vCPU/24 GiB','qualified':False,'cache_policy':'flush after upstream warmup','rates':[]}
 result['certified_head']=certified_head
 result['standalone_fp8']=standalone_fp8
 with (a.out/'server.log').open('w')as log:
  server=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
  try:
   async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=600))as session:
    start=time.monotonic()
    while True:
     if server.poll()is not None:raise RuntimeError('SGLang startup failed; see private server.log')
     try:
      async with session.get('http://127.0.0.1:8000/health',timeout=aiohttp.ClientTimeout(total=2))as r:
       if r.status==200:break
     except (aiohttp.ClientError,asyncio.TimeoutError):pass
     if time.monotonic()-start>1500:raise RuntimeError('SGLang startup did not finish')
     await asyncio.sleep(1)
    short=json.loads((R/'docs/minimal-serve/reference.json').read_text())['cases']
    timed=json.loads((R/'docs/gpu-serve/l1-parallel-128-reference.json').read_text())['cases'][0]
    for batch in map(int,a.batches.split(',')):
     for case,c in enumerate(short+[timed]):
      output=64 if case<5 else 128
      body={'input_ids':[c['input_ids']for _ in range(batch)],'sampling_params':{'temperature':0,'max_new_tokens':output,'ignore_eos':True},'return_logprob':not certified_head,'logprob_start_len':-1,'stream':False}
      async with session.post('http://127.0.0.1:8000/generate',json=body)as response:
       data=await response.json();assert response.status==200,data
      assert isinstance(data,list)and len(data)==batch
      ids=([row['output_ids']for row in data]if certified_head else [[int(v[1])for v in row['meta_info']['output_token_logprobs']]for row in data]);assert all(len(row)==output for row in ids)
      gate[f'{batch}/{case}']=ids
    (a.out/'gate.json').write_text(json.dumps(gate)+'\n')
    if a.reference:
     expected={k:v for k,v in json.loads(a.reference.read_text()).items()if k.split('/')[0]in a.batches.split(',')}
     equal=gate==expected
     info_only=os.environ.get('ENGINE_INFORMATIONAL_ONLY')=='1'
     assert not info_only or standalone_fp8
     if not info_only:assert equal,'Exact-token gate rejected candidate'
     result['stock_token_equality']=equal
     result['matched_tokens']=sum(x==y for k in gate for row,ref in zip(gate[k],expected[k])for x,y in zip(row,ref))
    if certified_head:
     head_stats=json.loads((a.out/'head-stats.json').read_text());assert head_stats['certified_calls']>0,head_stats
     result['certified_head_gate_stats']=head_stats
    result['informational_only']=os.environ.get('ENGINE_INFORMATIONAL_ONLY')=='1'
    result['qualified']=not result['informational_only'];result['checked_tokens']=sum(len(ids)for rows in gate.values()for ids in rows)
    print('ENGINE_TOKEN_GATE',a.variant,result['checked_tokens'],'exact'if result.get('stock_token_equality',True)else'mismatch; information only',flush=True)
   # The installed SGLang CLI owns request generation, HTTP timing and throughput.
   help_text=subprocess.check_output([python,'-m','sglang.bench_serving','--help'],text=True)
   backend='sglang-oai'if 'sglang-oai'in help_text else 'sglang'
   for batch in ([] if os.environ.get('ENGINE_SKIP_THROUGHPUT')=='1' else map(int,a.batches.split(','))):
    for shape in a.shapes.split(','):
     n,out=map(int,shape.split('/'));rows=[]
     for repeat in range(4):
      path=a.out/f'bench-{batch}-{n}-{out}-{repeat}.jsonl'
      args=[python,'-m','sglang.bench_serving','--backend',backend,'--host','127.0.0.1','--port','8000','--model',model,'--dataset-name','random','--dataset-path','/workspaces/engine/data/ShareGPT.json','--random-input-len',str(n),'--random-output-len',str(out),'--random-range-ratio','1','--num-prompts',str(max(32,batch*2)),'--max-concurrency',str(batch),'--seed',str(57+repeat),'--flush-cache','--output-file',str(path)]
      if '--disable-tqdm'in help_text:args+=['--disable-tqdm']
      with path.with_suffix('.log').open('w')as f:subprocess.run(args,stdout=f,stderr=subprocess.STDOUT,check=True)
      data=[json.loads(s)for s in path.read_text().splitlines()if s.strip()][-1]
      assert data['completed']==max(32,batch*2) and data['total_output_tokens']==max(32,batch*2)*out,'Incomplete HTTP benchmark'
      if repeat:rows.append(data)
     # Keep the upstream metric name in raw output; print only the accepted median.
     rate=statistics.median(r['output_throughput']for r in rows)
     result['rates'].append({'batch':batch,'input':n,'output':out,'tok_s':rate,'prompt_tok_s':statistics.median(r['input_throughput']for r in rows),'repeats':rows,'http_backend':backend})
     print('ENGINE_INFO_RATE'if result['informational_only']else'ENGINE_RATE',a.variant,batch,shape,rate,flush=True)
   if os.environ.get('ENGINE_ARRIVAL_RATES'):
    subprocess.run([python,str(Path(__file__).parent/'traffic.py'),'--out',str(a.out/'arrivals'),
      '--rates',os.environ['ENGINE_ARRIVAL_RATES']],check=True)
   if os.environ.get('ENGINE_NATIVE_COMPARE')=='1':
    subprocess.run([python,str(Path(__file__).parent/'traffic.py'),'--out',str(a.out/'matched-traffic'),
      '--closed','--batches',a.batches,'--server-pid',str(server.pid)],check=True)
   if a.profile:
    for profile_batch in map(int,a.batches.split(',')):
     async with aiohttp.ClientSession()as session:
      profile_dir=a.out/('profile'if ','not in a.batches else f'profile-b{profile_batch}')
      async with session.post('http://127.0.0.1:8000/start_profile',json={'output_dir':str(profile_dir),'activities':['CPU','GPU'],'with_stack':False})as r:assert r.status==200,await r.text()
      body={'input_ids':[timed['input_ids']for _ in range(profile_batch)],'sampling_params':{'temperature':0,'max_new_tokens':32,'ignore_eos':True}}
      async with session.post('http://127.0.0.1:8000/generate',json=body)as r:assert r.status==200,await r.text();await r.read()
      async with session.post('http://127.0.0.1:8000/stop_profile')as r:await r.read()
  finally:
   (a.out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
   if server.poll()is None:
    os.killpg(server.pid,signal.SIGTERM)
    try:server.wait(timeout=30)
    except subprocess.TimeoutExpired:os.killpg(server.pid,signal.SIGKILL);server.wait()
asyncio.run(main())

