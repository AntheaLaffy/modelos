#!/usr/bin/env python3
"""Production Strata HTTP/tokenizer frontend over the ring-0 token transport.

This is a serialized functional adapter, not optimized engine parity. The
unmodified pinned Service, chat template, tokenizer and HTTP handler run in an
external gateway, outside the kernel-only inference boundary.
"""
import argparse,importlib.util,json,os,socket,struct,subprocess,sys,threading,time,statistics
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
 def __init__(self,host,port):self.host=host;self.port=port;self.last={};self.records=[];self.serial=0;self.codec=threading.local()
 def alive(self):return True
 def generate(self,ids,max_new,sampling,cancel):
  if not 1<=len(ids)<=2048 or not 1<=max_new<=128:raise ValueError('native adapter supports prompt<=2048/output<=128')
  if sampling.get('temperature',0)!=0 or any(sampling.get(x,0) for x in ('presence_penalty','frequency_penalty')) or sampling.get('repetition_penalty',1)!=1:raise ValueError('greedy native adapter only')
  codec=self.codec;tokenizer_wall_ns=getattr(codec,'wall_ns',0);tokenizer_cpu_ns=getattr(codec,'cpu_ns',0);codec.wall_ns=codec.cpu_ns=0
  self.serial+=1;rid=self.serial;record=dict(tokenizer_wall_ns=tokenizer_wall_ns,tokenizer_cpu_ns=tokenizer_cpu_ns,id=rid,input_ids=list(ids),output_ids=[],token_ns=[],begin_ns=time.monotonic_ns(),complete=False)
  try:
   with socket.create_connection((self.host,self.port),timeout=120) as sock:
    sock.settimeout(max(120,(len(ids)+max_new)*0.5))
    sock.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
    sock.sendall(HEADER.pack(MAGIC,1,rid,len(ids))+struct.pack('<I',max_new)+struct.pack('<%dI'%len(ids),*ids))
    while True:
     magic,op,reply,value=HEADER.unpack(receive(sock,16))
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
 base=Path('/workspaces/build/core-strata');source=Path('/workspaces/modelos/baselines/strata');sys.path.insert(0,str(source));sys.path.insert(0,str(source/'tools'))
 import strata_tokenizer as st
 from serve.server import Service,serve
 from serve.frontend import ChatTemplate
 tokenizer=base/'gateway-tokenizer';tokenizer.mkdir(exist_ok=True)
 disk=Path('/var/tmp/modelos-disk-tier/pack-iq3_s-ed59f920.raw');debugfs=base/'tools/usr/sbin/debugfs'
 env=dict(os.environ,LD_LIBRARY_PATH=str(base/'tools/usr/lib/x86_64-linux-gnu')+':/workspaces/modelos/baselines/stock-root/usr/lib/x86_64-linux-gnu')
 for name in ('vocab.json','merges.txt','token_type.json','chat_template.jinja'):
  path=tokenizer/name
  if not path.exists():subprocess.run([str(debugfs),'-R',f'dump /pack/tokenizer/{name} {path}',str(disk)],env=env,check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
  assert path.exists() and path.stat().st_size<32<<20
 vocab=json.loads((tokenizer/'vocab.json').read_text());tokens=[None]*len(vocab)
 for text,i in vocab.items():tokens[i]=text
 tok=st.Tokenizer(tokens,(tokenizer/'merges.txt').read_text().split('\n'),json.loads((tokenizer/'token_type.json').read_text()))
 engine=NativeEngine(host,port)
 # Observe production encode calls, excluding nested encode->encode_marked
 # work. Each HTTP handler retains its own codec account through the FIFO.
 for name in ('encode','encode_marked'):
  original=getattr(tok,name)
  def observed(*args,_method=original,**kwargs):
   codec=engine.codec;depth=getattr(codec,'depth',0);codec.depth=depth+1;wall=time.monotonic_ns();cpu=time.thread_time_ns()
   try:return _method(*args,**kwargs)
   finally:
    codec.depth=depth
    if not depth:
     codec.wall_ns=getattr(codec,'wall_ns',0)+time.monotonic_ns()-wall;codec.cpu_ns=getattr(codec,'cpu_ns',0)+time.thread_time_ns()-cpu
  setattr(tok,name,observed)
 service=Service(engine,tok,ChatTemplate(tokenizer/'chat_template.jinja'));service.model_arch='qwen4exp'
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
 item=bench.text_prompts(tok,64,1,0,service)[0];reference=json.loads((a.run/'warmup.json').read_text());input_match=item['input_ids']==reference['input_ids']
 client=[]
 for _ in range(2):
  request=upstream.RequestFuncInput(prompt=item['text'],api_url=f'http://127.0.0.1:{a.http_port}/v1/chat/completions',prompt_len=64,output_len=16,model='qwen3.8-flash-next',lora_name='',image_data=None,extra_request_body={'temperature':0,'seed':42,'presence_penalty':0,'frequency_penalty':0,'repetition_penalty':1,'reasoning_effort':'none','chat_template_kwargs':{'enable_thinking':False},'stream_options':{'include_usage':True}})
  result=await upstream.async_request_openai_chat_completions(request);client.append(asdict(result));assert result.success,asdict(result)
 deadline=time.monotonic()+5
 while len(engine.records)<2 and time.monotonic()<deadline:await asyncio.sleep(.01)
 assert len(engine.records)==2 and all(r['complete'] and len(r['output_ids'])==16 for r in engine.records),engine.records
 mismatches=sum(r['output_ids']!=reference['output_ids'] for r in engine.records)
 result=dict(returncode=0,reference_input_match=input_match,reference_request_mismatch_rate=mismatches/len(engine.records),requests_retired=2,records=engine.records,client=client,boundary='DIAGNOSTIC external HTTP/tokenizer gateway, excluded from plan v2 final tables; production Strata HTTP/SSE over TCP, external production tokenizer/chat template/handler; common SGLang client; IQ3_S/IQ4_NL, 32768 MiB, serialized C1, repeated 64/16; ring-0 CPU/GPU, full prompt, greedy, no MTP/adaptive placement; functional gate, no performance claim')
 if a.shape:
  length,budget,clients=map(int,a.shape.split('/'));items=bench.text_prompts(tok,length,clients,8,service);start_index=len(engine.records)
  async def one(item):
   request=upstream.RequestFuncInput(prompt=item['text'],api_url=f'http://127.0.0.1:{a.http_port}/v1/chat/completions',prompt_len=length,output_len=budget,model='qwen3.8-flash-next',lora_name='',image_data=None,extra_request_body={'temperature':0,'seed':42,'presence_penalty':0,'frequency_penalty':0,'repetition_penalty':1,'reasoning_effort':'none','chat_template_kwargs':{'enable_thinking':False},'stream_options':{'include_usage':True}})
   response=await upstream.async_request_openai_chat_completions(request);assert response.success,asdict(response);return asdict(response)
  results=await asyncio.gather(*(one(item) for item in items));deadline=time.monotonic()+5
  while len(engine.records)<start_index+clients and time.monotonic()<deadline:await asyncio.sleep(.01)
  records=engine.records[start_index:];assert len(records)==clients and all(r['complete'] and len(r['output_ids'])==budget for r in records)
  result['reference_matrix_inputs_match']=sorted(tuple(r['input_ids']) for r in records)==sorted(tuple(item['input_ids']) for item in items)
  elapsed=max(r['start_time']+r['latency'] for r in results)-min(r['start_time'] for r in results)
  first=statistics.mean(r['token_ns'][0]-r['begin_ns'] for r in records)/1e9
  result['matrix']=dict(prompt_tokens=length,output_tokens_each=budget,clients=clients,output_tok_s=clients*budget/elapsed,http_input_tok_s=clients*length/elapsed,input_tok_s_to_first_native_token=length/first,ttft_p50_s=statistics.median(r['ttft'] for r in results),ttft_max_s=max(r['ttft'] for r in results),cohort_elapsed_s=elapsed,records=records,client=results,boundary='DIAGNOSTIC external HTTP/tokenizer gateway, excluded from plan v2 final tables; ModelOS native Strata IQ3_S/IQ4_NL; 32768 MiB, guest/worker counts recorded by the wrapper; production HTTP/SSE and tokenization in external gateway; common SGLang client; serial T1, greedy, no MTP/adaptive placement; actual output-ID count gate; input-to-first-native-token includes reset, binary TCP and first output, not pure GPU prefill')
  result['requests_retired']+=clients
 if a.chunked_prefill:
  result['boundary']=result['boundary'].replace('full prompt, greedy','T8-prefill/T1 decode, full prompt, greedy')
  if 'matrix' in result:result['matrix']['boundary']=result['matrix']['boundary'].replace('serial T1','T8-prefill/T1 decode')
 return result
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--native-host',default='127.0.0.1');p.add_argument('--native-port',type=int,default=17373);p.add_argument('--http-port',type=int,default=18096);p.add_argument('--out',type=Path,required=True);p.add_argument('--run',type=Path,required=True);p.add_argument('--chunked-prefill',action='store_true');p.add_argument('--shape',choices=('128/128/1','128/128/4','2048/16/4'));a=p.parse_args()
 assert a.out.resolve().is_relative_to('/workspaces/build/core-strata/native-runs');ok=False;server=None
 try:
  engine,service,tok,serve=frontend(a.out,a.native_host,a.native_port);server=serve(service,'127.0.0.1',a.http_port)
  import asyncio
  result=asyncio.run(gate(a,engine,service,tok));ok=True
 finally:
  if server:server.shutdown();server.server_close()
  if not ok:result=dict(returncode=1,records=engine.records if 'engine' in locals() else [])
  (a.out/'http-gate.json').write_text(json.dumps(result,indent=2)+'\n')
 print('STRATA_NATIVE_HTTP',json.dumps({k:v for k,v in result.items() if k not in ('records','client','matrix')}),flush=True)
if __name__=='__main__':main()
