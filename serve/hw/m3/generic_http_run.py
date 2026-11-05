#!/usr/bin/env python3
"""One diagnostic complete text HTTP/SSE gate;no throughput measurements."""
import argparse,http.client,json,os,subprocess,sys,time
from pathlib import Path
from boot_run import BASE,REPO,HERE,submit,save
sys.path.insert(0,str(REPO));from serve.eval.guest import launch,vendor,STOP,client_affinity
BATCH=int(os.environ.get('M3_GENERIC_BATCH','1'))
BUILD=BASE/'m3'/('generic64-boot-build-done.json'if BATCH==64 else'generic-boot-build-done.json')
ORACLE=Path('/workspaces/serve/dma-account-r6/image/text-reference.json'if BATCH==64 else'/workspaces/serve/m1-chunk-runtime-r1/image/text-reference.json')
def check(case):
 conn=http.client.HTTPConnection('10.0.2.15',8000,timeout=15)
 texts=case['text']if isinstance(case['text'],list)else[case['text']]
 expected=case['output_ids']if isinstance(case['output_ids'][0],list)else[case['output_ids']]
 expected_text=case['output_text']if isinstance(case['output_text'],list)else[case['output_text']]
 assert len(texts)==len(expected)==len(expected_text)==BATCH
 payload=dict(text=texts,sampling_params=dict(temperature=0,max_new_tokens=128,ignore_eos=True,stream_interval=1),stream=True)
 try:
  conn.request('POST','/generate',body=json.dumps(payload),headers={'Content-Type':'application/json'})
  response=conn.getresponse();assert response.status==200,response.status
  tokens=[[]for _ in expected];final_text=[''for _ in expected];events=[0 for _ in expected]
  while line:=response.readline():
   if not line.startswith(b'data: '):continue
   if line[6:].strip()==b'[DONE]':break
   row=json.loads(line[6:]);assert 'error'not in row,row
   index=row.get('index',0);assert 0<=index<BATCH,row
   tokens[index]=row['output_ids'];final_text[index]=row.get('text','');events[index]+=1
  assert tokens==expected,('exact token gate',tokens,expected)
  assert final_text==expected_text,('exact final text',final_text,expected_text)
  assert min(events)>=128,('Expected per-token SSE',events)
  return dict(requests=BATCH,tokens=sum(map(len,tokens)),sse_events=sum(events),min_sse_events=min(events),exact_tokens=True,exact_text=True)
 finally:conn.close()
def guest(root):
 root.mkdir(exist_ok=True);r=dict(pass_=False,start=time.time(),diagnostic=True,rm_linked=False,batch=BATCH,boundary='complete guest HTTP/SSE;text in/out;tokenizer and detokenizer inside;no throughput');text=''
 try:
  b=json.loads(BUILD.read_text());assert b['pass_']and b['http'],b
  save(Path('/workspaces/serve/last-guest.json'),dict(run=str(root),activity='hw M3 RM-free Qwen B1 guest text HTTP gate',time=time.time()))
  reserved=(b['payload_bytes']+4095)//4096*4;text_reserved=(b['text_asset_bytes']+4095)//4096*4
  cmd=['qemu-system-x86_64','-kernel',b['kernel'],'-append',f'console=ttyS0,115200 earlyprintk=serial,ttyS0,115200 keep_bootcon printk.time=1 panic=-1 efi=noruntime nokaslr memmap={reserved}K$0x100000000 memmap={text_reserved}K$0x{b["text_asset_phys"]:x}','-device',f'loader,file={b["payload"]},addr=0x100000000,force-raw=on','-device',f'loader,file={b["text_asset"]},addr=0x{b["text_asset_phys"]:x},force-raw=on']
  with launch(cmd,root,profile='small',lock_held=True)as vm:
   deadline=time.monotonic()+45
   while True:
    text=(root/'eval-boot.log').read_text(errors='replace')
    if'SERVE_READY port=8000 owner_http=1'in text:break
    if vm.poll()is not None:raise RuntimeError('HTTP guest exited before ready')
    if time.monotonic()>deadline:raise TimeoutError('45s RM-free HTTP readiness')
    if'Kernel panic'in text:raise RuntimeError('RM-free HTTP kernel panic')
    if'M3_BOOT_END status=-'in text:raise RuntimeError('RM-free bring-up failed')
    time.sleep(.05)
   vm.verify()
   cases=[c for c in json.loads(ORACLE.read_text())if c.get('batch')==BATCH and c.get('input_length')==128 and c.get('outputs')==128][:2];assert len(cases)==2
   with client_affinity():r['cases']=[check(c)for c in cases]
   text=(root/'eval-boot.log').read_text(errors='replace')
   if BATCH==64:
    for phase in [0,1]:assert f'M3_GENERIC_BUCKET phase={phase} batch=64 requests=64'in text,'B64 graph not completed'
   r.update(pass_=True,kernel_sha256=b['kernel_sha256'],matched=sum(c['tokens']for c in r['cases']),lines=[s for s in text.splitlines()if any(x in s for x in ['M3_GENERIC_','M3_BOOT_END','MODEL_OBJECTS','SERVE_READY'])])
 except BaseException as e:r['error']=repr(e)
 finally:
  r.update(vendor_after=hex(vendor()),end=time.time())
  if r['vendor_after']=='0xffff':STOP.write_text('hw M3 HTTP vendor ffff; last guest '+str(root)+'\n')
  save(root/'done.json',r)
 return r

def run(job):
 r=dict(pass_=False,start=time.time(),diagnostic=True,rm_linked=False)
 try:
  BUILD.unlink(missing_ok=True)
  with(job/'build.log').open('wb')as log:
   subprocess.run(['taskset','-c','20-23',sys.executable,str(HERE/'generic_boot_build.py')],env=dict(os.environ,M3_GENERIC_HTTP='1'),stdout=log,stderr=subprocess.STDOUT,check=True,timeout=600)
  subprocess.run(['flock','/workspaces/gpu.lock',sys.executable,str(HERE/'generic_http_run.py'),'guest',str(job/'guest')],check=True)
  row=json.loads((job/'guest/done.json').read_text());r['guest']=row
  if row['vendor_after']=='0xffff':raise RuntimeError('Real vendor ffff')
  if not row['pass_']:
   sys.path.insert(0,str(REPO/'serve/hw'));import remap
   try:r['health']=remap.health(job)
   except BaseException:
    STOP.write_text('hw M3 HTTP stock CUDA health failed; last guest '+str(job/'guest')+'\n');raise
  r['pass_']=row['pass_']
 except BaseException as e:r['error']=repr(e)
 finally:r['end']=time.time();save(job/'done.json',r)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['submit','run','guest']);p.add_argument('job',type=Path);a=p.parse_args()
 if a.action=='submit':submit(a.job,'generic_http_run.py')
 elif a.action=='run':run(a.job)
 else:guest(a.job)
