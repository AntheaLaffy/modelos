#!/usr/bin/env python3
"""Queue one RM-free production initialization/captured-output diagnostic."""
import argparse,json,re,subprocess,sys,time
from pathlib import Path
from boot_run import BASE,REPO,HERE,submit,save
sys.path.insert(0,str(REPO));from serve.eval.guest import launch,vendor,STOP
BUILD=BASE/'m3/generic-boot-build-done.json'
def guest(root):
 root.mkdir(exist_ok=True);r=dict(pass_=False,start=time.time(),diagnostic=True,rm_linked=False,token_gate=False);text=''
 try:
  b=json.loads(BUILD.read_text());assert b['pass_'],b
  save(Path('/workspaces/serve/last-guest.json'),dict(run=str(root),activity='hw M3 RM-free generic production captured-program diagnostic; not request gate',time=time.time()))
  reserved=(b['payload_bytes']+4095)//4096*4
  cmd=['qemu-system-x86_64','-kernel',b['kernel'],'-append',f'console=ttyS0,115200 earlyprintk=serial,ttyS0,115200 keep_bootcon printk.time=1 panic=-1 efi=noruntime nokaslr memmap={reserved}K$0x100000000','-device',f'loader,file={b["payload"]},addr=0x100000000,force-raw=on']
  with launch(cmd,root,profile='small',lock_held=True)as vm:
   deadline=time.monotonic()+45
   while True:
    text=(root/'eval-boot.log').read_text(errors='replace')
    m=re.search(r'M3_BOOT_END status=(-?\d+) operations=(\d+)[^\r\n]*\r?\n',text)
    if m:break
    if vm.poll()is not None:raise RuntimeError('No-RM generic guest exited before marker')
    if time.monotonic()>deadline:raise TimeoutError('45s RM-free generic initialization/program')
    if'Kernel panic'in text:raise RuntimeError('No-RM generic kernel panic')
    time.sleep(.05)
   vm.verify();r.update(status=int(m[1]),kernel_sha256=b['kernel_sha256'],lines=[s for s in text.splitlines()if any(x in s for x in ['M3_','GENERIC_PROVIDER','IMAGE_FENCE','MISMATCH'])])
   r['pass_']=r['status']==0 and'M3_GENERIC_CAPTURED_PROGRAM_PASS'in text
 except BaseException as e:r['error']=repr(e)
 finally:
  r.update(vendor_after=hex(vendor()),end=time.time())
  if r['vendor_after']=='0xffff':STOP.write_text('hw M3 generic no-RM vendor ffff; last guest '+str(root)+'\n')
  save(root/'done.json',r)
 return r

def run(job):
 r=dict(pass_=False,start=time.time(),diagnostic=True,rm_linked=False,token_gate=False)
 try:
  BUILD.unlink(missing_ok=True)
  with(job/'build.log').open('wb')as log:
   subprocess.run(['taskset','-c','20-23',sys.executable,str(HERE/'generic_boot_build.py')],stdout=log,stderr=subprocess.STDOUT,check=True,timeout=600)
  subprocess.run(['flock','/workspaces/gpu.lock',sys.executable,str(HERE/'generic_boot.py'),'guest',str(job/'guest')],check=True)
  row=json.loads((job/'guest/done.json').read_text());r['guest']=row
  if row['vendor_after']=='0xffff':raise RuntimeError('Real vendor ffff')
  if not row['pass_']:
   sys.path.insert(0,str(REPO/'serve/hw'));import remap
   try:r['health']=remap.health(job)
   except BaseException:
    STOP.write_text('hw M3 generic no-RM stock CUDA health failed; last guest '+str(job/'guest')+'\n');raise
  r['pass_']=row['pass_']
 except BaseException as e:r['error']=repr(e)
 finally:r['end']=time.time();save(job/'done.json',r)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['submit','run','guest']);p.add_argument('job',type=Path);a=p.parse_args()
 if a.action=='submit':submit(a.job,'generic_boot.py')
 elif a.action=='run':run(a.job)
 else:guest(a.job)
