#!/usr/bin/env python3
"""Production Strata HTTP/tokenizer frontend over the ring-0 token transport.

This is a serialized functional adapter, not optimized engine parity. The
unmodified pinned Service, chat template, tokenizer and HTTP handler run in an
external gateway, outside the kernel-only inference boundary.
"""
import argparse,importlib.util,json,os,socket,struct,subprocess,sys,threading,time
from pathlib import Path
MAGIC=0x31534f4d;HEADER=struct.Struct('<4I')
def receive(sock,n):
 data=bytearray()
 while len(data)<n:
  block=sock.recv(n-len(data))
  if not block:raise EOFError('native transport closed')
  data.extend(block)
 return bytes(data)
class NativeEngine:
 max_context=8192;batch=0
 def __init__(self,host,port):self.host=host;self.port=port;self.last={};self.records=[];self.serial=0
 def alive(self):return True
 def generate(self,ids,max_new,sampling,cancel):
  if not 1<=len(ids)<=2048 or not 1<=max_new<=128:raise ValueError('native adapter supports prompt<=2048/output<=128')
  if sampling.get('temperature',0)!=0 or any(sampling.get(x,0) for x in ('presence_penalty','frequency_penalty')) or sampling.get('repetition_penalty',1)!=1:raise ValueError('greedy native adapter only')
  self.serial+=1;rid=self.serial;record=dict(id=rid,input_ids=list(ids),output_ids=[],token_ns=[],begin_ns=time.monotonic_ns(),complete=False)
  try:
   with socket.create_connection((self.host,self.port),timeout=120) as sock:
    sock.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
    sock.sendall(HEADER.pack(MAGIC,1,rid,len(ids))+struct.pack('<I',max_new)+struct.pack('<%dI'%len(ids),*ids))
    while True:
     magic,op,reply,value=HEADER.unpack(receive(sock,16));assert magic==MAGIC and reply==rid
     if op==16:
      record['output_ids'].append(value);record['token_ns'].append(time.monotonic_ns())
      if cancel.is_set():return
      yield value
     elif op==17:
      if value:raise RuntimeError(('native terminal error',value))
      assert len(record['output_ids'])==max_new
      self.last={'prompt':len(ids),'generated':len(record['output_ids']),'reused':0};record['complete']=True;return
     else:raise RuntimeError(('native error frame',op,value))
  finally:
   record['end_ns']=time.monotonic_ns();self.records.append(record)
def frontend(out,host,port):
 base=Path('/workspaces/build/core-strata');source=base/'source';sys.path.insert(0,str(source));sys.path.insert(0,str(source/'tools'))
 import strata_tokenizer as st
 from serve.server import Service,serve
 from serve.frontend import ChatTemplate
 tokenizer=base/'gateway-tokenizer';tokenizer.mkdir(exist_ok=True)
 disk=Path('/var/tmp/modelos-disk-tier/pack-iq3_s-ed59f920.raw');debugfs=base/'tools/usr/sbin/debugfs'
 env=dict(os.environ,LD_LIBRARY_PATH=str(base/'tools/usr/lib/x86_64-linux-gnu')+':/workspaces/build/perf/root/usr/lib/x86_64-linux-gnu')
 for name in ('vocab.json','merges.txt','token_type.json','chat_template.jinja'):
  path=tokenizer/name
  if not path.exists():subprocess.run([str(debugfs),'-R',f'dump /pack/tokenizer/{name} {path}',str(disk)],env=env,check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
  assert path.exists() and path.stat().st_size<32<<20
 vocab=json.loads((tokenizer/'vocab.json').read_text());tokens=[None]*len(vocab)
 for text,i in vocab.items():tokens[i]=text
 tok=st.Tokenizer(tokens,(tokenizer/'merges.txt').read_text().split('\n'),json.loads((tokenizer/'token_type.json').read_text()))
 engine=NativeEngine(host,port);service=Service(engine,tok,ChatTemplate(tokenizer/'chat_template.jinja'));service.model_arch='qwen4exp'
 return engine,service,tok,serve
async def gate(a,engine,service,tok):
 import asyncio,inspect
 from types import SimpleNamespace
 from dataclasses import asdict
 from sglang.benchmark import serving as upstream
 # Same SSE-comment parsing compatibility used in both Linux Strata and
 # SGLang controls. Request construction and TTFT definitions stay upstream.
 original=inspect.getsource(upstream.async_request_openai_chat_completions)
 needle="                            if not chunk_bytes:\n";assert original.count(needle)==1
 exec(compile(original.replace(needle,"                            if not chunk_bytes or chunk_bytes.startswith(b':'):\n"),'<sglang-chat-sse-comments>','exec'),upstream.__dict__)
 upstream.args=SimpleNamespace(disable_stream=False,disable_ignore_eos=False,return_logprob=False,top_logprobs_num=0,cache_report=False,header=None)
 os.environ['OPENAI_API_KEY']='modelos-local-benchmark'
 spec=importlib.util.spec_from_file_location('strata_bench',Path(__file__).with_name('strata-bench.py'));bench=importlib.util.module_from_spec(spec);spec.loader.exec_module(bench)
 item=bench.text_prompts(tok,64,1,0,service)[0];reference=json.loads((a.run/'warmup.json').read_text());assert item['input_ids']==reference['input_ids']
 client=[]
 for _ in range(2):
  request=upstream.RequestFuncInput(prompt=item['text'],api_url=f'http://127.0.0.1:{a.http_port}/v1/chat/completions',prompt_len=64,output_len=16,model='qwen3.8-flash-next',lora_name='',image_data=None,extra_request_body={'temperature':0,'seed':42,'presence_penalty':0,'frequency_penalty':0,'repetition_penalty':1,'reasoning_effort':'none','chat_template_kwargs':{'enable_thinking':False},'stream_options':{'include_usage':True}})
  result=await upstream.async_request_openai_chat_completions(request);client.append(asdict(result));assert result.success and result.ttft>0,asdict(result)
 deadline=time.monotonic()+5
 while len(engine.records)<2 and time.monotonic()<deadline:await asyncio.sleep(.01)
 assert len(engine.records)==2 and all(r['complete'] and r['input_ids']==reference['input_ids'] and r['output_ids']==reference['output_ids'] for r in engine.records),engine.records
 return dict(returncode=0,output_ids_matched=32,requests_retired=2,records=engine.records,client=client,boundary='production Strata HTTP/SSE over TCP, external production tokenizer/chat template/handler; common SGLang client; IQ3_S/IQ4_NL, 32768 MiB, serialized C1, repeated 64/16; ring-0 CPU/GPU, full prompt, greedy, no MTP/adaptive placement; functional gate, no performance claim')
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--native-host',default='127.0.0.1');p.add_argument('--native-port',type=int,default=17373);p.add_argument('--http-port',type=int,default=18096);p.add_argument('--out',type=Path,required=True);p.add_argument('--run',type=Path,required=True);a=p.parse_args()
 assert a.out.resolve().is_relative_to('/workspaces/build/core-strata/native-runs');ok=False;server=None
 try:
  engine,service,tok,serve=frontend(a.out,a.native_host,a.native_port);server=serve(service,'127.0.0.1',a.http_port)
  import asyncio
  result=asyncio.run(gate(a,engine,service,tok));ok=True
 finally:
  if server:server.shutdown();server.server_close()
  if not ok:result=dict(returncode=1,records=engine.records if 'engine' in locals() else [])
  (a.out/'http-gate.json').write_text(json.dumps(result,indent=2)+'\n')
 print('STRATA_NATIVE_HTTP',json.dumps({k:v for k,v in result.items() if k not in ('records','client')}),flush=True)
if __name__=='__main__':main()
