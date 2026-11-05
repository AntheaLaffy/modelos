#!/usr/bin/env python3
"""Production Qwen over Rust object TCP service; caller holds gpu.lock.

Milestone only: the 448-token SGLang gate, then warm HTTP/SSE B1 measurements.
Raw results stay in /workspaces/serve. No generated evidence enters the repo.
"""
import argparse,asyncio,importlib.util,itertools,json,os,re,shutil,socket,statistics,struct,subprocess,sys,threading,time
from pathlib import Path
import aiohttp
from aiohttp import web
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('/workspaces/serve/current-image'));p.add_argument('--launch',choices=['wfi','profile','chain','cached'],default='wfi');p.add_argument('--command-memory',choices=['system','vram'],default='system');p.add_argument('--metadata',choices=['system','vram','copy'],default='system');p.add_argument('--gpu-timestamps',action='store_true');p.add_argument('--shape',choices=['128/128','64/1','512/1','1024/1','4096/1','both','prefill','ledger'],default='128/128');p.add_argument('--batch',type=int,choices=[1,4,16,32,64]);p.add_argument('--batches',nargs='+',type=int,choices=[1,4,16,32,64]);p.add_argument('--repeats',type=int,default=5);p.add_argument('--composed-control',action='store_true',help='Explicitly select the retired composed provider as a control');p.add_argument('--gate-shape',action='store_true',help='Qualify only the requested input/output shape; report the scoped token count');p.add_argument('--linux-endpoint',type=int,help='Already running same-Rust Linux control TCP port; caller owns its guest');p.add_argument('--text-reference',type=Path,help='Worker references containing exact-length text prompts; include server tokenization/detokenization');p.add_argument('--accounting',action='store_true',help='One timed accounting request after throughput; supported image only');p.add_argument('--owner-tcp',action='store_true',help='ModelOS TCP and Rust scheduling on the same CPL-0 owner');p.add_argument('--bar-output-control',action='store_true',help='Control only: read the sampled GPU slot instead of captured pinned-host DMA');p.add_argument('--launch-control',choices=['original','resident','grouped'],help='Control only: compare replay/reset/publication policies with identical GPU bytes')
p.add_argument('--restore-policy',choices=['original','largest-pages','reverse','pitch','compress','single-tenant'],default='original',help='Control only: change one RM restoration policy, retaining captured GPU bytes and VAs')
p.add_argument('--native-text-gateway',action='store_true',help='Direct guest HTTP/SSE with the production CPU text component')
p.add_argument('--guest-host',default='10.0.2.15',help='Direct guest TCP address supplied by the frozen launcher')
p.add_argument('--text-http-endpoint',type=int,help='Host-forwarded HTTP port for the same-component Linux gateway')
p.add_argument('--tail-config',type=Path,help='Open-loop SGLang streaming-client tails; skip closed-loop throughput rows')
p.add_argument('--tail-reference',type=Path,help='Independent cross-bucket ShareGPT worker reference for this tail pair')
p.add_argument('--async-control',choices=['synchronous','submit-poll'],default='submit-poll',help='Same captured resident plan: synchronous adapter control or split Engine submission/poll')
p.add_argument('--compiled-tail-config',type=Path,help='Compiled plan-v2 text workload after closed-loop rows; direct in-guest HTTP only')
p.add_argument('--idle-samples',type=int,default=0,help='Diagnostic B1 requests after 5 s idle; final plan uses 100')
a=p.parse_args()
input_len,output_len=map(int,('128/128' if a.shape in ('both','prefill','ledger') else a.shape).split('/'))
repo=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(repo/'serve/kernels'));from guest import DEVICES,STOP,devices,mark_guest,stop_gpu
sys.path.insert(0,str(repo))
from serve.eval.guest import launch,client_affinity
from image_platform import OVMF_CODE,OVMF_VARS
sys.path.insert(0,str(repo/'serve/gpu-l1/throughput'));import protocol
gateway_spec=importlib.util.spec_from_file_location('production_gateway',Path(__file__).with_name('gateway.py'));gateway=importlib.util.module_from_spec(gateway_spec);gateway_spec.loader.exec_module(gateway)
application,HEADER,MAGIC=gateway.application,gateway.HEADER,gateway.MAGIC
spec=importlib.util.spec_from_file_location('native_guest',repo/'serve/kernels/native-guest.py');helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
b=json.loads((a.root/'binding.json').read_text());generic=b.get('provider')=='generic-restore'
a.accounting=a.accounting or b.get('accounting',False)
a.native_text_gateway=a.native_text_gateway or b.get('native_text_gateway',False)
a.owner_tcp=a.owner_tcp or b.get('owner_tcp',False)
if a.owner_tcp and a.linux_endpoint:p.error('--owner-tcp requires the ModelOS guest')
if a.text_reference is None and b.get('text_reference'):
 a.text_reference=Path(b['text_reference']);a.gate_shape=True
tokenizer=None
if a.text_reference and not a.native_text_gateway:
 os.environ['TOKENIZERS_PARALLELISM']='false'
 from transformers import AutoTokenizer
 tokenizer=AutoTokenizer.from_pretrained('/workspaces/models/qwen3-0.6b/hf',local_files_only=True)
if not generic and not a.composed_control:p.error('The composed provider is control-only; use a capture-restore image, or --composed-control for its comparison.')
before=devices();assert not STOP.exists() and before[DEVICES[0]]['vendor']=='0x10de';assert all(d['driver']=='vfio-pci' for d in before.values())
run=a.root/(('linux-run-'if a.linux_endpoint else'run-')+time.strftime('%Y%m%dT%H%M%SZ',time.gmtime()));run.mkdir();shutil.copyfile(OVMF_VARS,run/'vars.fd')
with socket.socket() as s:s.bind(('127.0.0.1',0));port=a.linux_endpoint or s.getsockname()[1]
with socket.socket() as s:s.bind(('127.0.0.1',0));text_port=a.text_http_endpoint or s.getsockname()[1]
if a.native_text_gateway and (not generic or not a.text_reference or a.owner_tcp):p.error('The direct text gateway requires a generic text image with threaded Rust transport')
if a.native_text_gateway and a.linux_endpoint and not a.text_http_endpoint:p.error('The Linux text gateway needs --text-http-endpoint')
port=a.linux_endpoint or 7373;text_port=a.text_http_endpoint or 8000
qmp=run/'qmp.sock';cmd=['qemu-system-x86_64','-machine','q35,accel=kvm','-cpu','host,host-phys-bits=on','-global','q35-pcihost.pci-hole64-size=128G','-smp','4','-m','24576','-nodefaults','-display','none','-serial','stdio','-no-reboot','-monitor','none','-qmp',f'unix:{qmp},server=on,wait=off','-kernel',str(a.root/'bzImage' if generic and (a.root/'bzImage').exists() else a.root/'native/arch/x86/boot/bzImage'),'-append','console=ttyS0,115200 earlyprintk=serial,ttyS0,115200 keep_bootcon printk.time=1 panic=-1 efi=noruntime ip=10.0.2.15::10.0.2.2:255.255.255.0:modelos:eth0:off '+f'memmap={b["reserved_bytes"]//1024}K$0x100000000','-drive',f'if=pflash,format=raw,unit=0,file={OVMF_CODE},readonly=on','-drive',f'if=pflash,format=raw,unit=1,file={run}/vars.fd','-device',f'loader,file={b["snapshot"]}/memory.bin,addr={b["data_phys"]},force-raw=on',*(['-device',f'loader,file={a.root}/modules.bin,addr={b["modules_phys"]},force-raw=on']if not generic else[]),'-netdev',f'user,id=n,hostfwd=tcp:127.0.0.1:{port}-:7373','-device','virtio-net-pci,netdev=n']
if a.native_text_gateway and not a.linux_endpoint:
 cmd[cmd.index('-netdev')+1]+=f',hostfwd=tcp:127.0.0.1:{text_port}-:8000'
 cmd[cmd.index('-append')+1]+=f' memmap={(b["text_asset_bytes"]+4095)//4096*4}K$0x{b["text_asset_phys"]:x}'
 cmd+=['-device',f'loader,file={b["text_asset"]},addr={b["text_asset_phys"]},force-raw=on']
if a.owner_tcp:cmd[cmd.index('-append')+1]+=' modelos_core_owner_tcp=1'
if generic:cmd[cmd.index('-append')+1]+=' modelos_generic_async='+str(int(a.async_control=='submit-poll'))
if a.launch_control:
 if not generic or a.linux_endpoint:p.error('--launch-control requires a native image')
 cmd[cmd.index('-append')+1]+=' modelos_generic_launch='+a.launch_control
if a.restore_policy!='original':
 if not generic or a.linux_endpoint:p.error('--restore-policy requires a native image')
 cmd[cmd.index('-append')+1]+=' modelos_image_policy='+a.restore_policy
if a.bar_output_control:
 if not generic or a.linux_endpoint:p.error('--bar-output-control requires a native image')
 cmd[cmd.index('-append')+1]+=' modelos_generic_bar_output=1'
if not generic:cmd[cmd.index('-append')+1]+=' modelos_launch='+a.launch+' l1_launch_memory='+a.command_memory+' modelos_metadata='+a.metadata+' modelos_launch_timestamps='+str(int(a.gpu_timestamps))
for d in DEVICES:cmd+=['-device','vfio-pci,host='+d]
result={'tokenization_included':bool(a.text_reference),'linux_control':bool(a.linux_endpoint),'boundary':'SGLang one_batch_server HTTP/SSE client -> external token gateway -> QEMU TCP -> in-guest Rust Image/Instance/Request -> copied SGLang production kernels; tokenizer excluded','command':cmd,'pass':False}
result['owner_tcp']=a.owner_tcp
result['async_control']=a.async_control
result['gateway_placement']=('same-component Linux'if a.linux_endpoint else'ring0')if a.native_text_gateway else'host Python'
result['launch_control']=a.launch_control or 'resident'
result['restore_policy']=a.restore_policy
result['bar_output_control']=a.bar_output_control
result['engine']='stock Linux, libcuda, same Rust objects and captured tuned graphs'if a.linux_endpoint else'ModelOS capture-restore production SGLang kernels'
if a.linux_endpoint:result['command']=None;result['linux_endpoint']=port
if a.text_reference:result['boundary']='SGLang one_batch_server HTTP/SSE TCP client with text -> gateway tokenizer/detokenizer -> guest TCP -> Rust Image/Instance/Request -> captured tuned SGLang kernels; warm engine; cold image restore excluded'
if a.native_text_gateway:result['boundary']='SGLang one_batch_server HTTP/SSE TCP text client -> guest production tokenizer/detokenizer and HTTP/SSE -> loopback TCP -> Rust Image/Instance/Request -> captured tuned SGLang kernels; warm engine; cold image restore excluded'
async def control(op):
 r,w=await asyncio.open_connection(a.guest_host,port);w.write(HEADER.pack(MAGIC,op,99999,0));await w.drain();h=HEADER.unpack(await r.readexactly(16))
 if op==3:out=dict(zip(['live','arena_bytes','admitted','released','peak','user_tasks','steps','prefix_hits','prefix_publishes','prefix_skipped'],struct.unpack('<10Q',await r.readexactly(80))))
 else:assert h==(MAGIC,17,99999,0),h;out={}
 w.close();await w.wait_closed();return out
async def profile_control(op,arg=0):
 r,w=await asyncio.open_connection(a.guest_host,port);w.write(HEADER.pack(MAGIC,op,99998,arg));await w.drain();h=HEADER.unpack(await r.readexactly(16))
 if op==7:
  assert h==(MAGIC,18,99998,16),h
  keys=['version','prefill_calls','decode_calls','prefill_ns','decode_ns','input_copy_ns','output_copy_ns','launch_ns','gpu_span_ns','gpu_valid_calls','core_ns','tcp_ns','nic_ns','nic_available','prefill_gpu_ns','decode_gpu_ns']
  out=dict(zip(keys,struct.unpack('<16Q',await r.readexactly(128))))
 else:assert h==(MAGIC,17,99998,0),h;out={}
 w.close();await w.wait_closed();return out
async def linux_io_mode(mode):
 r,w=await asyncio.open_connection(a.guest_host,port);w.write(HEADER.pack(MAGIC,10,99997,mode));await w.drain();h=HEADER.unpack(await r.readexactly(16));assert h[:3]==(MAGIC,17,99997),h
 w.close();await w.wait_closed();return h[3]
async def benchmark(batch):
 batch_result={};assert batch<=b['batch_size'];checks=[]
 if generic:
  references=[r for r in json.loads(Path(a.text_reference or b['reference']).read_text())if r.get('phase')!='warmup'];cases=[]
  for row in references:
   inputs=row['input_ids'];outputs=row['output_ids'];size=len(inputs)if isinstance(inputs[0],list)else 1
   if size!=batch:continue
   for index,(ids,tokens) in enumerate(zip(inputs if size>1 else[inputs],outputs if size>1 else[outputs])):
    case=dict(case=len(cases),input_ids=ids,output_ids=tokens)
    if 'text'in row:case['text']=row['text'][index]if size>1 else row['text']
    if 'output_text'in row:case['output_text']=row['output_text'][index]if size>1 else row['output_text']
    cases.append(case)
 else:cases=json.loads((Path(b['snapshot'])/'result.json').read_text())['cases']
 if batch>1 and not generic:
  c=cases[0];cases=[dict(case=i,input_ids=c['input_ids'][i*128:(i+1)*128],output_ids=c['output_ids'][i*128:(i+1)*128]) for i in range(batch)]
 if a.gate_shape:
  shapes={(128,128),(64,1),(512,1),(1024,1)} if a.shape=='ledger' and batch==1 else {(input_len,output_len)}
  cases=[c for c in cases if (len(c['input_ids']),len(c['output_ids'])) in shapes]
 long=next(c for c in cases if len(c['input_ids'])==input_len and len(c['output_ids'])==output_len)
 if a.native_text_gateway:
  api=dict(completed=[],accounting=dict(tokenize_ns=0,detokenize_ns=0,envelope_ns=0,requests=0));app=None;protocol.BASE_URL='http://'+a.guest_host+':'+str(text_port)
 else:
  api=application(a.guest_host,port,batch,continuous=b.get('admission')=='continuous',tokenizer=tokenizer,atomic_batch=b.get('atomic_batch_admission',False));app=web.AppRunner(api);await app.setup();site=web.TCPSite(app,'127.0.0.1',0);await site.start();protocol.BASE_URL='http://127.0.0.1:'+str(site._server.sockets[0].getsockname()[1])
 try:
  from sglang.benchmark import one_batch_server as harness
  from types import SimpleNamespace
  async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=300)) as session:
   async def checked_native(group):
    payload={'input_ids':[c['input_ids'] for c in group],'sampling_params':{'temperature':0,'max_new_tokens':len(group[0]['output_ids']),'ignore_eos':True,'stream_interval':1},'stream':True}
    if a.text_reference:payload['text']=[c['text']for c in group];payload.pop('input_ids')
    got=[[] for _ in group];got_text=[''for _ in group]
    async with session.post(protocol.BASE_URL+'/generate',json=payload) as response:
     response.raise_for_status()
     async for line in response.content:
      if not line.startswith(b'data: ') or line[6:].strip()==b'[DONE]':continue
      d=json.loads(line[6:]);assert 'error' not in d,d;got[d['index']]=d['output_ids'];got_text[d['index']]=d.get('text','')
    for c,tokens,text in zip(group,got,got_text):
     assert tokens==c['output_ids'],('gate',c['case'],tokens)
     if 'output_text'in c:assert text==c['output_text'],('gate text',c['case'],text,c['output_text'])
    return sum(map(len,got))
   if batch==1:
    for c in cases:checks.append(await checked_native([c]))
   else:
    for first in range(0,len(cases),batch):checks.append(await checked_native(cases[first:first+batch]))
   batch_result['gate_scope']=a.shape if a.gate_shape else 'all image references';batch_result['gate_tokens']=sum(checks);assert batch_result['gate_tokens']==sum(len(c['output_ids']) for c in cases) and batch_result['gate_tokens']>=(2*batch*output_len if a.gate_shape else 448 if batch==1 else batch*128)
   rows=[];group=[long] if batch==1 else cases[:batch]
   # Retain the upstream HTTP client, stream recorder and metric formulas.
   # Supply the already SGLang-gated token-ID corpus instead of random IDs.
   original_dataset=harness.get_dataset
   harness.get_dataset=lambda *args,**kw:[SimpleNamespace(prompt=c['input_ids']) for c in group]
   try:
    for bench_input,bench_output in ([(128,128),(64,1),(512,1),(1024,1)] if a.shape=='ledger' and batch==1 else [(128,128)] if a.shape=='ledger' else [(128,128),(64,1)] if a.shape=='both' else [(512,1),(1024,1),(4096,1)] if a.shape=='prefill' else [(input_len,output_len)]):
     if batch==1:group=[next(c for c in cases if len(c['input_ids'])==bench_input and len(c['output_ids'])==bench_output)]
     modes=[0,1,3]if a.linux_endpoint and await linux_io_mode(3)else[None]
     shape_rows=[];failed_modes=set()
     for mode,repeat in itertools.product(modes,range(a.repeats)):
      if mode in failed_modes:continue
      if mode is not None and repeat==0:await linux_io_mode(mode)
      start_completed=len(api['completed'])
      gateway_before=dict(api['accounting']);gateway_cpu_start=time.thread_time_ns()
      try:
       if a.text_reference:
        from boundary import measure
        measured_row,measured_tokens=await asyncio.to_thread(measure,protocol.BASE_URL,group,bench_input,bench_output,run/'harness.jsonl','modelos-production-text')
        measured=SimpleNamespace(**measured_row)
       else:
        measured=await asyncio.to_thread(harness.run_one_case,url=protocol.BASE_URL,batch_size=batch,input_len=bench_input,output_len=bench_output,temperature=0,ignore_eos=True,return_logprob=False,stream_interval=1,input_len_step_percentage=0,run_name='modelos-production',result_filename=str(run/'harness.jsonl'),tokenizer=None,dataset_name='random-ids')
      except AssertionError as error:
       if not(a.linux_endpoint and mode):raise
       assert (await control(3))['live']==0,'Failed I/O tuning retained Requests'
       failed_modes.add(mode);await linux_io_mode(0)
       result.setdefault('linux_tuning_rejections',[]).append(dict(batch=batch,input_len=bench_input,output_len=bench_output,mode=mode,error=repr(error)))
       continue
      gateway_cpu_elapsed=time.thread_time_ns()-gateway_cpu_start
      done=[dict(index=i,output_ids=tokens)for i,tokens in enumerate(measured_tokens)]if a.native_text_gateway else api['completed'][start_completed:];assert len(done)==batch,('HTTP completions',len(done),batch)
      if any(r['output_ids']!=group[r['index']]['output_ids']for r in done):result['failed_http']=done
      for r in done:assert r['output_ids']==group[r['index']]['output_ids'],('HTTP tokens',repeat,r['index'],[(j,t,group[r['index']]['output_ids'][j])for j,t in enumerate(r['output_ids'])if t!=group[r['index']]['output_ids'][j]][:8])
      row=vars(measured).copy();row.update(repeat=repeat,whole_request_tokens_per_second=bench_output*batch/measured.latency)
      prompt_rate=bench_output==1 and bench_input>=512
      row.update(rate_unit='prompt tok/s' if prompt_rate else 'output tok/s',matched_tokens_per_second=row['input_throughput'] if prompt_rate else row['output_throughput'] if bench_output>1 else row['whole_request_tokens_per_second'],full_tokens_per_second=(bench_input if prompt_rate else bench_output)*batch/measured.latency)
      row['gateway_accounting']={key:api['accounting'][key]-gateway_before[key]for key in gateway_before};row['gateway_accounting']['total_cpu_ns']=gateway_cpu_elapsed
      if a.native_text_gateway:row['gateway_accounting']=dict(available=False,collection='separate accounting request')
      row['linux_io_mode']=mode;shape_rows.append(row)
      result.setdefault('linux_tuning_samples'if a.linux_endpoint else'samples',[]).append(dict(row,gate_tokens=batch_result['gate_tokens'],gate_scope=batch_result['gate_scope']))
      (run/'result.json').write_text(json.dumps(result,indent=2)+'\n')
      print('PRODUCTION_TCP_SAMPLE',json.dumps(dict(shape=f'{bench_input}/{bench_output}',batch=batch,precision='BF16',linux_io_mode=mode,provider='linux-cuda-graph'if a.linux_endpoint else b.get('provider','composed-control'),gate_scope=batch_result['gate_scope'],gate_tokens=batch_result['gate_tokens'],repeat=repeat,rate_unit=row['rate_unit'],matched_tokens_per_second=row['matched_tokens_per_second'],full_tokens_per_second=row['full_tokens_per_second'])),flush=True)
     selected=max([m for m in modes if m not in failed_modes],key=lambda m:statistics.median(row['full_tokens_per_second']for row in shape_rows if row['linux_io_mode']==m))
     chosen=[row for row in shape_rows if row['linux_io_mode']==selected];rows.extend(chosen)
     if a.linux_endpoint:
      result.setdefault('samples',[]).extend(dict(row,gate_tokens=batch_result['gate_tokens'],gate_scope=batch_result['gate_scope'])for row in chosen)
      if selected is not None:await linux_io_mode(selected)
      print('LINUX_IO_SELECTION',json.dumps(dict(batch=batch,input_len=bench_input,output_len=bench_output,mode=selected,median_full=statistics.median(row['full_tokens_per_second']for row in chosen))),flush=True)
     if a.accounting and a.text_reference and ((bench_input,bench_output)==(128,128)and batch in(1,4,16,64)or(batch,bench_input,bench_output)==(1,512,1)):
      from boundary import measure
      clock=time.pthread_getcpuclockid(threading.get_ident());accounting={}
      def gateway_profile(op):
       import requests
       response=requests.get(protocol.BASE_URL+'/modelos_gateway_profile?op='+str(op),timeout=30);response.raise_for_status();return response.json()
      def account_begin():
       asyncio.run(profile_control(8,1))
       if a.native_text_gateway:return dict(gateway=gateway_profile(1),cpu=0)
       return dict(gateway=dict(api['accounting']),cpu=time.clock_gettime_ns(clock))
      def account_end():
       cpu=time.clock_gettime_ns(clock)-accounting['before']['cpu'];counters=asyncio.run(profile_control(7));asyncio.run(profile_control(8,0))
       if a.native_text_gateway:
        counters['gateway']=gateway_profile(0);counters['tcp_ns']+=counters['gateway']['tcp_ns'];return counters
       counters['gateway']={key:api['accounting'][key]-accounting['before']['gateway'][key]for key in api['accounting']};counters['gateway']['total_cpu_ns']=cpu;return counters
      accounting.update(begin=account_begin,end=account_end)
      try:
       accounting_row,_=await asyncio.to_thread(measure,protocol.BASE_URL,group,bench_input,bench_output,run/'accounting-harness.jsonl','service-accounting',accounting)
       counters=accounting['after']
      finally:await profile_control(8,0)
      counters.update(batch=batch,input_len=bench_input,output_len=bench_output,gate_tokens=batch_result['gate_tokens'],latency_ns=round(accounting_row['latency']*1e9))
      result.setdefault('accounting',[]).append(counters)
      (run/'result.json').write_text(json.dumps(result,indent=2)+'\n')
      print('SERVICE_ACCOUNTING',json.dumps(counters),flush=True)
   finally:harness.get_dataset=original_dataset
   batch_result['rows']=rows
   if batch==1 and a.idle_samples:
    from boundary import measure
    idle_case=next(c for c in cases if len(c['input_ids'])==128 and len(c['output_ids'])==128)
    batch_result['idle']=[]
    for sample in range(a.idle_samples):
     import requests
     await asyncio.to_thread(lambda: requests.post(protocol.BASE_URL+'/flush_cache',timeout=30).raise_for_status())
     await asyncio.sleep(5)
     row,_=await asyncio.to_thread(measure,protocol.BASE_URL,[idle_case],128,128,run/'idle-harness.jsonl','modelos-idle-text',cache_policy='preflushed')
     batch_result['idle'].append(dict(sample=sample,idle_s=5,ttft_ms=row['last_ttft']*1000,latency_ms=row['latency']*1000,token_gate='128/128'))
   functional=cases
   if batch>1 and generic:
    from continuous import stable_cases
    vectors=stable_cases(b['reference']);functional=[vectors[i%len(vectors)]for i in range(batch)]
    batch_result['functional_vectors']=[dict(distinct_inputs=len(vectors),reference_buckets=v['reference_buckets'])for v in vectors]
   result['qualification_stage']='continuous HTTP B'+str(batch)
   if batch>1 and b.get('admission')=='continuous':
    from continuous import check
    batch_result['continuous_http']=await check(application,a.guest_host,port,functional,batch,base_url=protocol.BASE_URL)
   result['qualification_stage']='cancellation B'+str(batch)
   if batch>1:
    from bench import binary
    cancelled=await asyncio.gather(*(binary(port,c['input_ids'],128,90000+i,4 if i==0 else 0,host=a.guest_host) for i,c in enumerate(functional[:batch])))
    batch_result['cancellation']=cancelled
    for i,r in enumerate(cancelled):
     assert r['output_ids']==functional[i]['output_ids'][:len(r['output_ids'])],('cancel-isolation',i,[(j,x,functional[i]['output_ids'][j])for j,x in enumerate(r['output_ids'])if x!=functional[i]['output_ids'][j]][:8])
     assert r['reason']==(1 if i==0 else 0),('cancel-reason',i,r['reason'])
     assert (4<=len(r['output_ids'])<128) if i==0 else len(r['output_ids'])==128,('cancel-count',i,len(r['output_ids']))
    batch_result['cancellation']=cancelled
   batch_result.update(rows=rows,gateway_accounting=dict(available=False,collection='separate accounting request')if a.native_text_gateway else dict(api['accounting']),stats=await control(3));assert batch_result['stats']['live']==0 and (batch_result['stats']['user_tasks']>0 if a.linux_endpoint else batch_result['stats']['user_tasks']==0);assert batch_result['stats']['admitted']==batch_result['stats']['released']
  return batch_result
 finally:
  if app is not None:await app.cleanup()
async def suite():
 if a.tail_config:
  assert a.native_text_gateway and a.tail_reference,'Tail boundary requires the direct text component and independent ShareGPT worker oracle'
  from tails import run as tail_run
  async def health(phase=None):
   if phase is not None:mark_guest(run,result['engine']+'; '+phase)
   if devices()[DEVICES[0]]['vendor']=='0xffff':
    stop_gpu(run,'open-loop text tails');raise RuntimeError('GPU config vendor 0xffff during tails')
  try:
   async def idle_account(operation):
    import requests
    url='http://'+a.guest_host+':'+str(text_port)
    def get(path):
     response=requests.get(url+path,timeout=30);response.raise_for_status();return response.json()
    if operation=='host-touch':
     start=time.perf_counter();await asyncio.to_thread(get,'/model_info');return(time.perf_counter()-start)*1000
    if operation=='begin':
     await profile_control(8,1);await asyncio.to_thread(get,'/modelos_gateway_profile?op=1');return
    assert operation=='end'
    counters=await profile_control(7);await profile_control(8,0)
    counters['gateway']=await asyncio.to_thread(get,'/modelos_gateway_profile?op=0');return counters
   result['tails']=await tail_run('http://'+a.guest_host+':'+str(text_port),a.tail_reference,a.tail_config,run,health,idle_account)
   result['gate_tokens']=result['tails']['gate_tokens'];result['tail_token_gate_pass']=result['tails']['token_gate_pass']
  finally:
   for _ in range(100):
    final_stats=await control(3)
    if not final_stats['live']:break
    await asyncio.sleep(.01)
   result['stats']=final_stats
   if not final_stats['live']:await control(4)
   assert final_stats['live']==0 and final_stats['admitted']==final_stats['released'],'Tail Requests did not retire'
   assert a.linux_endpoint or final_stats['user_tasks']==0
  return
 assert not(a.batch and a.batches),'Choose --batch or --batches'
 summaries=[]
 try:
  for batch in a.batches or [a.batch or b['batch_size']]:
   summary=await benchmark(batch);summary['batch_size']=batch;summaries.append(summary)
   result.update(benchmarks=summaries,rows=[row for summary in summaries for row in summary['rows']],gate_tokens=sum(summary['gate_tokens'] for summary in summaries),stats=summaries[-1]['stats'])
   (run/'result.json').write_text(json.dumps(result,indent=2)+'\n')
  if a.compiled_tail_config:
   assert a.native_text_gateway and not a.linux_endpoint,'Compiled workload requires in-guest text HTTP'
   config=json.loads(a.compiled_tail_config.read_text())
   config.update(url=protocol.BASE_URL+'/generate',qemu_pids=[vm.pid,*map(int,vm.record['vhost_threads'])],launcher_manifest=str(run/'launcher.json'),output=str(run/'compiled-tail.json'),raw_output=str(run/'compiled-tail.jsonl'),diagnostic=True)
   path=run/'compiled-tail-config.json';path.write_text(json.dumps(config)+'\n')
   import requests
   requests.post(protocol.BASE_URL+'/flush_cache',timeout=30).raise_for_status()
   subprocess.run([config.get('binary','/workspaces/serve/loadgen/loadgen'),str(path)],check=True)
   result['compiled_tail']=json.loads((run/'compiled-tail.json').read_text())
 finally:
  final_stats=await control(3);result['stats']=final_stats
  if final_stats['live']==0:await control(4)
boot=run/'eval-boot.log'
try:
 if a.linux_endpoint:
  with client_affinity():asyncio.run(suite())
  result['pass']=True
 else:
  with boot.open('wb') as f:
   mark_guest(run,'ModelOS production text TCP; policy '+a.restore_policy+'; batches '+str(a.batches or[a.batch or b['batch_size']])+'; shape '+a.shape+'; gateway '+result['gateway_placement'])
   vm=launch(cmd,run,profile='small',lock_held=True)
   result['command']=vm.args;result['launcher']=str(run/'launcher.json')
   try:
    deadline=time.monotonic()+max(300,120*((b["reserved_bytes"]+(1<<30)-1)//(1<<30)))
    while time.monotonic()<deadline and vm.poll() is None:
     text=boot.read_text(errors='replace')
     if 'SERVE_READY port=7373' in text and(not a.native_text_gateway or 'TEXT_GATEWAY_READY port=8000'in text):break
     if 'Kernel panic' in text:raise RuntimeError('kernel panic')
     rejected=re.search(r'L1_RM_CALL replay-resources status=(0x[0-9a-fA-F]+)',text)
     if rejected and int(rejected[1],16):raise RuntimeError(('image restore rejected',a.restore_policy,rejected[1]))
     time.sleep(.2)
    assert 'SERVE_READY port=7373' in text and 'MODEL_OBJECTS ready=1 rust=1' in text,'service not ready'
    vm.verify()
    with vm.client_affinity():asyncio.run(suite())
    result['pass']=True
   finally:
    if vm.poll() is None:
     vm.close()
    result['qemu_exit']=vm.wait(timeout=20)
except BaseException as e:
 import traceback
 result['error']=repr(e);result['traceback']=traceback.format_exc()
finally:
 result['after']=devices()
 if result['after'][DEVICES[0]]['vendor']=='0xffff':stop_gpu(run,'ModelOS text TCP; policy '+a.restore_policy+'; gateway '+result['gateway_placement'])
 text=boot.read_text(errors='replace')if boot.exists()else''
 result['kernel_gates']={'cpl0_mm_none':'L1_RM_CONTEXT cpl=0 mm=none' in text,'rust_objects':'MODEL_OBJECTS ready=1 rust=1' in text,'no_initramfs':'SERVE_USER_ENTRY compiled_out=1 no_initramfs=1' in text and '-initrd' not in cmd,'no_libcuda':'no_libcuda=1' in text}
 if a.native_text_gateway and not a.linux_endpoint:result['kernel_gates']['native_text_gateway']='TEXT_GATEWAY_READY port=8000 cpl=0 mm=none'in text
 result['pass']=result['pass'] and before==result['after'] and (bool(a.linux_endpoint) or (result.get('qemu_exit')==0 and all(result['kernel_gates'].values())))
 result['requests']=re.findall(r'PRODUCTION_REQUEST[^\n]+',text)
 result['cohorts']=re.findall(r'PRODUCTION_COHORT[^\n]+',text)
 result['accounts']=re.findall(r'PRODUCTION_ACCOUNT[^\n]+',text)
 (run/'result.json').write_text(json.dumps(result,indent=2)+'\n');print('PRODUCTION_TCP_RESULT',run,json.dumps({k:v for k,v in result.items() if k in ('pass','error','gate_tokens','accounts','stats','after','tail_token_gate_pass')}),flush=True)
 if result['pass']and not a.tail_config:print('PRODUCTION_TCP_RATES',[round(r['matched_tokens_per_second'],3) for r in result['rows']],flush=True)
raise SystemExit(0 if result['pass'] else 1)
