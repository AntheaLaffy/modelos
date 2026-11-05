#!/usr/bin/env python3
"""One diagnostic complete text HTTP/SSE gate;no throughput measurements."""
import argparse,http.client,json,os,subprocess,sys,time
from pathlib import Path
from boot_run import BASE,REPO,HERE,submit,save
sys.path.insert(0,str(REPO));from serve.eval.guest import launch,vendor,STOP,client_affinity
BUILD=BASE/'m3/generic-boot-build-done.json'
ORACLE=Path('/workspaces/serve/m1-chunk-runtime-r1/image/text-reference.json')
def check(case):
 conn=http.client.HTTPConnection('10.0.2.15',8000,timeout=15)
 payload=dict(text=[case['text']],sampling_params=dict(temperature=0,max_new_tokens=128,ignore_eos=True,stream_interval=1),stream=True)
 try:
  conn.request('POST','/generate',body=json.dumps(payload),headers={'Content-Type':'application/json'})
  response=conn.getresponse();assert response.status==200,response.status
  tokens=[];final_text='';events=0
  while line:=response.readline():
   if not line.startswith(b'data: '):continue
   if line[6:].strip()==b'[DONE]':break
   row=json.loads(line[6:]);assert 'error'not in row,row
   assert row.get('index',0)==0,row
   tokens=row['output_ids'];final_text=row.get('text','');events+=1
  assert tokens==case['output_ids'],('exact token gate',tokens,case['output_ids'])
  assert final_text==case['output_text'],('exact final text',final_text,case['output_text'])
  assert events>=128,('Expected per-token SSE',events)
  return dict(tokens=len(tokens),sse_events=events,exact_tokens=True,exact_text=True)
 finally:conn.close()
def guest(root):
 root.mkdir(exist_ok=True);r=dict(pass_=False,start=time.time(),diagnostic=True,rm_linked=False,batch=1,boundary='complete guest HTTP/SSE;text in/out;tokenizer and detokenizer inside;no throughput');text=''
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
   cases=[c for c in json.loads(ORACLE.read_text())if len(c['input_ids'])==128 and len(c['output_ids'])==128][:2];assert len(cases)==2
   with client_affinity():r['cases']=[check(c)for c in cases]
   text=(root/'eval-boot.log').read_text(errors='replace')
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
