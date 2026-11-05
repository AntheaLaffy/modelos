#!/usr/bin/env python3
"""Isolate fatal native-library exits from the shared GPU/guest owner."""
import json,os,subprocess,sys,time,traceback
import requests
from pathlib import Path
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
job=Path(sys.argv[1]);cfg=json.loads((job/'job.json').read_text());result=dict(pass_=False)
def save(path,row):
 temporary=path.with_suffix('.next');temporary.write_text(json.dumps(row,indent=2)+'\n');temporary.replace(path)
try:
 os.sched_setaffinity(0,{20,21,22,23})
 from sglang.benchmark import one_batch_server
 import torch
 assert (torch.ones(2,2)@torch.ones(2,2)).tolist()==[[2.,2.],[2.,2.]]
 save(job/'client-ready.json',dict(torch=torch.__version__,native_cpu_library_initialized=True))
 while not(job/'client-start.json').exists():time.sleep(.1)
 activation=json.loads((job/'client-start.json').read_text());base=activation['base']
 assert cfg['engine'].startswith('sglang'),'OpenAI closed-loop adapter is not yet connected to this diagnostic'
 sys.path.insert(0,str(REPO/'serve/gpu-l1/production'));from boundary import measure
 cases=[]
 with Path(cfg['corpus']).open()as source:
  for line in source:
   c=json.loads(line)
   if c['shape']=='128/128':cases.append(c)
   if len(cases)==256:break
 assert len(cases)==256
 # Independent untimed calls to the original production endpoint. No image,
 # capture hook, custom sampler, or output-based corpus selection is used.
 original,ids=measure(base,cases[:1],128,128,job/'reference-harness.jsonl','original-worker-B1')
 closed_cases=[dict(cases[0],output_ids=ids[0],output_text=original['output_texts'][0])]
 measured,output=measure(base,closed_cases,128,128,job/'closed-harness.jsonl','production-B1')
 result['closed_loop']=dict(batch=1,input_tokens=128,output_tokens=128,latency_s=measured['latency'],output_tokens_per_second=128/measured['latency'],token_gate='128/128')
 save(job/'client-progress.json',result)
 with(job/'reference-corpus.jsonl').open('w')as dest:
  for start in range(0,len(cases),64):
   group=cases[start:start+64];row,outputs=measure(base,group,128,128,job/'reference-harness.jsonl','original-worker-B64')
   for c,tokens,text in zip(group,outputs,row['output_texts']):
    c['references']={cfg['engine']:dict(output_ids=tokens,output_text=text)};dest.write(json.dumps(c,separators=(',',':'))+'\n')
 # Flush once before the trace. Warmed executable/weights remain resident.
 requests.get(base+'/flush_cache',timeout=30).raise_for_status()
 load=dict(engine=cfg['engine'],protocol='sglang',model='perf',url=base+'/generate',corpus=str(job/'reference-corpus.jsonl'),shape='128/128',rate=32,duration_s=2,seed=20261105,diagnostic=True,launcher_manifest=activation['launcher'],qemu_pids=activation['qemu_pids'],output=str(job/'loadgen.json'),raw_output=str(job/'requests.jsonl'))
 save(job/'loadgen-config.json',load);result['stage']='compiled open-loop endpoint diagnostic';save(job/'client-progress.json',result)
 subprocess.run([str(job/'loadgen'),str(job/'loadgen-config.json')],check=True)
 result['open_loop']=json.loads((job/'loadgen.json').read_text())
 result['pass_']=True
except BaseException as e:result.update(error=repr(e),traceback=traceback.format_exc())
finally:save(job/'client-done.json',result)
raise SystemExit(0 if result['pass_']else 1)
