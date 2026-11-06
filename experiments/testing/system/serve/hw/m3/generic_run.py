#!/usr/bin/env python3
"""Two short shared-launcher initialization captures of production Qwen.

No throughput run and no claim of exact tokens; this prepares the RM-free
production consumer. Always writes the lane end marker on failure too.
"""
import argparse,json,os,re,subprocess,sys,time
from pathlib import Path
from boot_run import BASE,REPO,HERE,submit,save
sys.path.insert(0,str(REPO));from serve.eval.guest import launch,vendor,STOP
BATCH=int(os.environ.get('M3_GENERIC_BATCH','1'))
BUILD=BASE/'m3'/('generic64-build-done.json'if BATCH==64 else'generic-build-done.json')
def guest(root):
 root.mkdir(exist_ok=True);r=dict(pass_=False,start=time.time(),diagnostic=True,rm_linked=True,token_gate=False);text=''
 try:
  b=json.loads(BUILD.read_text());assert b['pass_'],b
  save(Path('/workspaces/serve/last-guest.json'),dict(run=str(root),activity='hw M3 production generic initialization capture; full RM; no token gate',time=time.time()))
  size=b['payload_bytes'];reserved=(size+4095)//4096*4
  cmd=['qemu-system-x86_64','-kernel',b['kernel'],'-append',f'console=ttyS0,115200 earlyprintk=serial,ttyS0,115200 keep_bootcon printk.time=1 panic=-1 efi=noruntime nokaslr memmap={reserved}K$0x100000000','-device',f'loader,file={b["payload"]},addr=0x100000000,force-raw=on']
  with launch(cmd,root,profile='small',lock_held=True)as vm:
   deadline=time.monotonic()+90
   while True:
    text=(root/'eval-boot.log').read_text(errors='replace')
    if'M3_GENERIC_CAPTURE_PASS rm_linked=1 token_gate=0\n'in text or'M3_GENERIC_CAPTURE_PASS rm_linked=1 token_gate=0\r\n'in text:break
    if vm.poll()is not None:raise RuntimeError('Producer exited before initialization marker')
    if time.monotonic()>deadline:raise TimeoutError('90s production capture initialization')
    if any(x in text for x in ['Kernel panic','L1_RM_PROBE_FAIL','M3_ARENA_EXHAUSTED']):raise RuntimeError('Production capture initialization fault')
    time.sleep(.05)
   m=re.search(r'M3_CAPTURE_READY ([^\r\n]*\brm_linked=1)\r?\n',text);assert m,'Missing complete capture marker'
   fields=dict(x.split('=',1)for x in m[1].split());r['capture']=fields
   assert int(fields['dropped'])==0 and int(fields['exhaustions'])==0,fields
   assert'GENERIC_PROVIDER_READY'in text
   vm.verify();size=int(fields['bytes']);address=int(fields['tape'],16);assert 0<size<=2<<30
   previous=vm.qmp_socket.gettimeout();vm.qmp_socket.settimeout(60)
   try:vm.qmp('pmemsave',dict(val=address,size=size,filename=str(root/'tape.bin')))
   finally:vm.qmp_socket.settimeout(previous)
   assert(root/'tape.bin').stat().st_size==size
   r.update(pass_=True,kernel_sha256=b['kernel_sha256'],lines=[s for s in text.splitlines()if any(x in s for x in ['M3_GENERIC_','GENERIC_PROVIDER_READY','M3_CAPTURE_READY'])])
 except BaseException as e:r['error']=repr(e)
 finally:
  r.update(vendor_after=hex(vendor()),end=time.time())
  if r['vendor_after']=='0xffff':STOP.write_text('hw M3 generic vendor ffff; last guest '+str(root)+'\n')
  save(root/'done.json',r)
 return r

def run(job):
 r=dict(pass_=False,start=time.time(),diagnostic=True,rm_linked=True,token_gate=False)
 try:
  BUILD.unlink(missing_ok=True)
  with(job/'build.log').open('wb')as log:
   subprocess.run(['taskset','-c','20-23',sys.executable,str(HERE/'generic_build.py')],stdout=log,stderr=subprocess.STDOUT,check=True,timeout=600)
  for label in ['a','b']:
   subprocess.run(['flock','/workspaces/gpu.lock',sys.executable,str(HERE/'generic_run.py'),'guest',str(job/label)],check=True)
   row=json.loads((job/label/'done.json').read_text());r[label]=row
   if row['vendor_after']=='0xffff':raise RuntimeError('Real vendor ffff')
   if not row['pass_']:
    sys.path.insert(0,str(REPO/'serve/hw'));import remap
    try:r['health']=remap.health(job)
    except BaseException:
     STOP.write_text('hw M3 generic stock CUDA health failed; last guest '+str(job/label)+'\n');raise
   assert row['pass_'],row.get('error')
  from compile_boot import records
  identities=[]
  for label in ['a','b']:
   identities.append([(a,k,d.hex())for s,t,a,k,d in records(job/label/'tape.bin')if k in [13,39,40]])
  assert identities[0]==identities[1],'Production allocation/alias/submit-token identities differ between boots'
  r.update(pass_=True,identity_records=len(identities[0]))
 except BaseException as e:r['error']=repr(e)
 finally:r['end']=time.time();save(job/'done.json',r)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['submit','run','guest']);p.add_argument('job',type=Path);a=p.parse_args()
 if a.action=='submit':submit(a.job,'generic_run.py')
 elif a.action=='run':run(a.job)
 else:guest(a.job)
