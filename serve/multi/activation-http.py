#!/usr/bin/env python3
"""Activation diagnostic: parked A, fresh SGLang B, real text HTTP/SSE first token.

Final plan-v2 launcher, host generator placement and 20-sample run are pending.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.paths import paths
import json
import os
import re
import signal
import subprocess
import time
import urllib.request


ROOT=paths['multi']
RUN=ROOT/'linux-disk'
HOST='127.0.0.1'


def request(port,path,body=None):
    req=urllib.request.Request(f'http://{HOST}:{port}'+path,data=None if body is None else json.dumps(body).encode(),headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=600)as response:return response.read()


def token(port,text,begin):
    body=dict(model='perf',prompt=text,max_tokens=1,temperature=0,stream=True,return_token_ids=True,ignore_eos=True,add_special_tokens=False)
    req=urllib.request.Request(f'http://{HOST}:{port}/v1/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
    ids=[];output='';first=None
    with urllib.request.urlopen(req,timeout=600)as response:
        for line in response:
            if not line.startswith(b'data: ')or line[6:].strip()==b'[DONE]':continue
            for choice in json.loads(line[6:]).get('choices',[]):
                new=choice.get('token_ids')or[]
                if new and first is None:first=time.perf_counter_ns()-begin
                ids.extend(new);output+=choice.get('text')or''
    assert len(ids)==1 and first is not None,('short HTTP stream',ids,output)
    return dict(ids=ids,text=output,ttft_ns=first,complete_ns=time.perf_counter_ns()-begin)


def disk_bytes():
    return int(Path('/sys/block/vda/stat').read_text().split()[2])*512


def stop(process):
    if process is None:return
    if process.poll()is None:
        try:os.killpg(process.pid,signal.SIGTERM)
        except ProcessLookupError:pass
        try:process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            try:os.killpg(process.pid,signal.SIGKILL)
            except ProcessLookupError:pass
            process.wait()


def launch(name,model,port,hooks,host='127.0.0.1'):
    stage=RUN/name;stage.mkdir(exist_ok=True)
    command=[sys.executable,'-m','sglang.launch_server','--model-path',str(model),'--served-model-name','perf','--host',host,'--port',str(port),'--dtype','bfloat16','--context-length','8192','--mem-fraction-static','.85','--max-running-requests','128','--max-total-tokens','65536','--chunked-prefill-size','8192','--attention-backend','triton','--cuda-graph-bs-decode','1','--cuda-graph-backend-prefill','disabled','--enable-memory-saver','--skip-server-warmup']
    if port == 8301:
        # SGLang memory-saver discards weights by default. A must survive parking.
        command += ['--enable-weights-cpu-backup']
    environment=dict(os.environ,PYTHONPATH=str(hooks),MODELOS_MULTI_PHASE_STAGE=str(stage))
    log=(stage/'server.log').open('wb')
    begin=time.perf_counter_ns()
    process=subprocess.Popen(command,env=environment,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    log.close()
    try:
        deadline=time.monotonic()+420
        while True:
            if process.poll()is not None:raise RuntimeError(f'{name} exited: inspect {stage}/server.log')
            try:request(port,'/model_info');break
            except Exception:
                if time.monotonic()>deadline:raise
                time.sleep(.02)
        return process,begin,time.perf_counter_ns(),stage
    except BaseException:stop(process);raise


def main():
    from transformers import AutoTokenizer
    RUN.mkdir(exist_ok=True)
    hooks=RUN/'activation-hooks';hooks.mkdir(exist_ok=True)
    # Cheap wall timers around original production setup methods, outside timed kernels.
    (hooks/'sitecustomize.py').write_text('''import json,time
from sglang.srt.model_executor.model_runner import ModelRunner
def timed(original,name):
 def call(self,*args,**kwargs):
  begin=time.perf_counter_ns()
  try:return original(self,*args,**kwargs)
  finally:
   model=getattr(self,'model',None)
   weights=sum(p.numel()*p.element_size() for p in model.parameters())if name=='load_model'and model is not None else None
   print('MULTI_SETUP_PHASE '+json.dumps(dict(name=name,ns=time.perf_counter_ns()-begin,weight_bytes=weights)),flush=True)
 return call
for name in ('init_device','load_model','init_cuda_graphs'):
 if hasattr(ModelRunner,name):setattr(ModelRunner,name,timed(getattr(ModelRunner,name),name))
''')
    a_model=ROOT/'models/smollm2-135m';b_model=ROOT/'linux-disk-model/hf'
    def prompt(model,index):
        tokenizer=AutoTokenizer.from_pretrained(model,local_files_only=True)
        ids=tokenizer.encode(('A careful student explains the sky, trees, rivers and daily work. '*100),add_special_tokens=False)[:128]
        # Unique last content for each diagnostic; choose by rotating the source text.
        if index:
            ids=tokenizer.encode((f'Example {index}: '+('Explain a practical scientific observation in plain language. '*100)),add_special_tokens=False)[:128]
        text=tokenizer.decode(ids,clean_up_tokenization_spaces=False)
        assert len(tokenizer.encode(text,add_special_tokens=False))==128
        return text
    a_prompt=prompt(a_model,0);prompts=[prompt(b_model,i+1)for i in range(3)]
    rows=[];a=None;b=None
    try:
        a,_,_,_=launch('active-a',a_model,8301,hooks)
        expected_a=token(8301,a_prompt,time.perf_counter_ns())
        # Generate B's independent original-worker first-token/text references untimed.
        request(8301,'/release_memory_occupation',{})
        b,_,_,_=launch('oracle-b',b_model,8300,hooks)
        references=[]
        for text in prompts:
            request(8300,'/flush_cache?timeout=30',{})
            references.append(token(8300,text,time.perf_counter_ns()))
        stop(b);b=None
        for repetition,(text,reference)in enumerate(zip(prompts,references)):
            request(8301,'/resume_memory_occupation',{})
            request(8301,'/flush_cache?timeout=30',{})
            resident_a=token(8301,a_prompt,time.perf_counter_ns())
            assert resident_a['ids']==expected_a['ids']and resident_a['text']==expected_a['text'], ('A after CPU-backup resume',expected_a,resident_a)
            for path in b_model.glob('*.safetensors'):
                with path.open('rb')as f:os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_DONTNEED)
            before=disk_bytes();begin=time.perf_counter_ns()
            request(8301,'/release_memory_occupation',{})
            parked=time.perf_counter_ns()
            b,spawn,ready,stage=launch(f'fresh-b-{repetition}',b_model,8300,hooks)
            output=token(8300,text,begin)
            exact=output['ids']==reference['ids']and output['text']==reference['text']
            after=disk_bytes();stop(b);b=None
            phases=[json.loads(m)for m in re.findall(r'MULTI_SETUP_PHASE (\{[^\r\n]+\})',(stage/'server.log').read_text(errors='replace'))]
            row=dict(repeat=repetition,total_ns=output['ttft_ns'],park_a_ns=parked-begin,spawn_to_ready_ns=ready-spawn,ready_to_first_ns=output['ttft_ns']-(ready-begin),disk_bytes=after-before,phases=phases,exact=exact,prompt_tokens=128,output_tokens=1)
            rows.append(row);print('MULTI_HTTP_DISK_ACTIVATE',json.dumps(row),flush=True)
            assert exact,row
        request(8301,'/resume_memory_occupation',{})
        final_a=token(8301,a_prompt,time.perf_counter_ns());assert final_a['ids']==expected_a['ids']and final_a['text']==expected_a['text']
    finally:
        stop(b);stop(a)
        result=dict(passed=len(rows)==3 and all(r['exact']for r in rows),diagnostic=True,boundary='Already-booted guest and serving A. Timer includes parking A, fresh SGLang B process/CUDA context, local ext4/virtio disk, engine factory, original production prefill, server tokenizer/detokenizer and HTTP/SSE over guest loopback TCP to first exact token/text. 128/1, context 8192, memory fraction .85, max requests 128. Diagnostic: shared hw launcher/tap, host pinning/quiet-host setup and final 20 samples remain pending; no ratio to the old native captured-prefix BAR diagnostic.',rows=rows)
        (RUN/'result.json').write_text(json.dumps(result,indent=2))
    if not result['passed']:raise RuntimeError('HTTP activation diagnostic failed; inspect own logs')


if __name__=='__main__':main()
