#!/usr/bin/env python3
"""Queue one no-RM first-event diagnostic; always write its end marker."""
import argparse,fcntl,json,os,re,shutil,subprocess,sys,time
from pathlib import Path
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[2];BASE=Path('/workspaces/hw');BUILD=BASE/'m3/boot-build-done.json'
sys.path.insert(0,str(REPO));from serve.eval.guest import launch,vendor,STOP
def save(path,row):path.write_text(json.dumps(row,indent=2)+'\n')
def guest(root):
 root.mkdir(exist_ok=True);r=dict(pass_=False,start=time.time(),diagnostic=True,rm_linked=False,checkpoint_a=False);text=''
 try:
  built=json.loads(BUILD.read_text());assert built['pass_'],built
  save(Path('/workspaces/serve/last-guest.json'),dict(run=str(root),activity='hw M3 no-RM FSP/GSP first-event diagnostic',time=time.time()))
  cmd=['qemu-system-x86_64','-kernel',built['kernel'],'-append','console=ttyS0,115200 earlyprintk=serial,ttyS0,115200 keep_bootcon printk.time=1 panic=-1 efi=noruntime nokaslr']
  with launch(cmd,root,profile='small',lock_held=True)as vm:
   deadline=time.monotonic()+45
   while True:
    text=(root/'eval-boot.log').read_text(errors='replace')
    end=re.search(r'M3_BOOT_END status=(-?\d+) operations=(\d+)',text)
    if end:break
    if vm.poll()is not None:raise RuntimeError('No-RM guest exited before marker')
    if time.monotonic()>deadline:raise TimeoutError('45s no-RM boot diagnostic')
    if'Kernel panic'in text:raise RuntimeError('No-RM kernel panic')
    time.sleep(.05)
   vm.verify();r.update(status=int(end[1]),operations=int(end[2]),kernel_sha256=built['kernel_sha256'],lines=[s for s in text.splitlines()if any(x in s for x in('M3_BOOT_','M3_CUBIN_','M3_RUNTIME_'))])
   marker='M3_BOOT_PROTOCOL_PASS'if built.get('full_protocol')else'M3_BOOT_FIRST_EVENT_PASS'
   r['checkpoint_a']='M3_CUBIN_PASS words=32'in text
   r['pass_']=r['status']==0 and marker in text and r['checkpoint_a']
   if built.get('runtime_probe'):
    r['runtime_api_pass']='M3_RUNTIME_API_PASS'in text
    r['pass_']=r['pass_']and r['runtime_api_pass']
   if built.get('runtime_objects'):
    r['runtime_objects_pass']='M3_RUNTIME_OBJECTS_END status=0'in text
    r['pass_']=r['pass_']and r['runtime_objects_pass']
   if not r['pass_']:
    # Fixed-RAM GSP logs/trace/context input region; a bounded 3MiB local
    # diagnostic, never committed. Export while this failed guest is alive.
    vm.qmp('pmemsave',dict(val=0x405800000,size=0x300000,filename=str(root/'gsp-memory.bin')))
    vm.qmp('pmemsave',dict(val=0x400400000,size=0x100000,filename=str(root/'gsp-shadow.bin')))
    if built.get('fault_capture'):vm.qmp('pmemsave',dict(val=0x47f000000,size=0x40000,filename=str(root/'fault-ring.bin')))
 except BaseException as e:r['error']=repr(e)
 finally:
  r['vendor_after']=hex(vendor());r['end']=time.time()
  if r['vendor_after']=='0xffff':STOP.write_text('hw M3 no-RM vendor ffff; last guest '+str(root)+'\n')
  save(root/'done.json',r)
 return r
def run(job):
 r=dict(pass_=False,start=time.time(),diagnostic=True,checkpoint_a=False)
 try:
  # The detached queue controller owns this CPU child. An interactive exec
  # session may be torn down when the lane yields, so never depend on one
  # to finish a build and eventually create a marker. No GPU lock is held.
  BUILD.unlink(missing_ok=True)
  with(job/'build.log').open('wb')as log:
   command=['taskset','-c','20-23',sys.executable,str(HERE/'build_boot.py'),'--full','--literal-reads']
   if(job/'capture-input.json').exists():
    config=json.loads((job/'capture-input.json').read_text());command+=['--capture',config['capture']]
    if config.get('fault_capture'):command+=['--fault-capture',config['fault_capture']]
    if config.get('runtime_probe'):command+=['--runtime-probe']
    if config.get('runtime_objects'):command+=['--runtime-objects']
   subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=600)
  assert json.loads(BUILD.read_text())['pass_'],'No-RM CPU build failed'
  subprocess.run(['flock','/workspaces/gpu.lock',sys.executable,str(HERE/'boot_run.py'),'guest',str(job/'guest')],check=True)
  row=json.loads((job/'guest/done.json').read_text());r['guest']=row
  r['checkpoint_a']=row.get('checkpoint_a',False)
  if row['vendor_after']=='0xffff':raise RuntimeError('Real vendor ffff')
  if not row['pass_']:
   sys.path.insert(0,str(REPO/'serve/hw'));import remap
   try:r['health']=remap.health(job)
   except BaseException:
    STOP.write_text('hw M3 no-RM stock CUDA health failed; last guest '+str(job/'guest')+'\n');raise
  r['pass_']=row['pass_']
 except BaseException as e:r['error']=repr(e)
 finally:r['end']=time.time();save(job/'done.json',r)
def submit(job,entry='boot_run.py',capture_root=None,fault_capture=False,runtime_probe=False,runtime_objects=False):
 job=job.resolve();assert job.is_relative_to(BASE);job.mkdir(exist_ok=False)
 try:
  if capture_root:save(job/'capture-input.json',dict(capture=str(capture_root.resolve()),fault_capture=fault_capture,runtime_probe=runtime_probe,runtime_objects=runtime_objects))
  with(BASE/'queue.lock').open('a')as lock:
   fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);source=job/'source';source.mkdir()
   archive=subprocess.Popen(['git','archive','HEAD','serve/eval/guest.py','serve/hw/m3','serve/hw/runtime','serve/core/Cargo.toml','serve/core/src','serve/core/freestanding/Cargo.toml','serve/core/kernel.rs','serve/core/core.h','serve/core/transport.c','serve/core/Makefile.kernel','serve/core/owner-transport.h','serve/core/http-owner.c','serve/cpu-text/owner-platform.c','serve/cpu-text/bridge.h','serve/net/net.h','serve/gpu-l1/generic','serve/kernels/image-restore.h','serve/gpu-l1/production/split_plan.py','serve/hw/remap.py','serve/hw/disk.py'],cwd=REPO,stdout=subprocess.PIPE);subprocess.run(['tar','-xf','-','-C',str(source)],stdin=archive.stdout,check=True);archive.stdout.close();assert archive.wait()==0
   shutil.copyfile(REPO/'serve/eval/guest.py',source/'serve/eval/guest.py')
   dest=source/'serve/hw/m3';dest.mkdir(exist_ok=True)
   for p in HERE.iterdir():
    if p.suffix in('.py','.c','.h','.md'):shutil.copyfile(p,dest/p.name)
   shutil.copytree(HERE.parent/'runtime',source/'serve/hw/runtime',dirs_exist_ok=True)
   with(job/'job.log').open('wb')as log:child=subprocess.Popen([sys.executable,str(dest/entry),'run',str(job)],stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True,pass_fds=(lock.fileno(),))
   save(job/'queued.json',dict(pid=child.pid,marker=str(job/'done.json')));print(job/'done.json')
 except BaseException as e:save(job/'done.json',dict(pass_=False,error=repr(e)));raise
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['submit','pipeline','run','guest']);p.add_argument('job',type=Path);p.add_argument('--capture',type=Path);p.add_argument('--fault-capture',choices=['physical','unbuffered']);p.add_argument('--runtime-probe',action='store_true');p.add_argument('--runtime-objects',action='store_true');a=p.parse_args()
 if a.action=='submit':submit(a.job,capture_root=a.capture,fault_capture=a.fault_capture,runtime_probe=a.runtime_probe,runtime_objects=a.runtime_objects)
 elif a.action=='pipeline':submit(a.job,'pipeline.py')
 elif a.action=='run':run(a.job)
 else:guest(a.job)
