#!/usr/bin/env python3
"""One queued M3 producer pair. Each fresh guest has a separate GPU flock.

These guests still contain full RM. Capturing a cubin does not satisfy M3(a).
The tape is exported only after its append log is frozen, without pausing QEMU.
"""
import argparse,fcntl,hashlib,json,os,re,shutil,subprocess,sys,time
from pathlib import Path
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[2];BASE=Path('/workspaces/hw');BUILD=BASE/'m3/build-done.json'
sys.path.insert(0,str(REPO));from serve.eval.guest import launch,vendor,STOP

def save(path,row):path.write_text(json.dumps(row,indent=2)+'\n')
def guest(root):
 root.mkdir(exist_ok=True);result=dict(pass_=False,start=time.time(),rm_linked=True,checkpoint_a=False,role='full-RM producer capture only');text=''
 try:
  built=json.loads(BUILD.read_text());assert built['pass_'],built
  save(Path('/workspaces/serve/last-guest.json'),dict(run=str(root),activity='hw M3 fixed-RAM capture; full RM producer; existing integer cubin',time=time.time()))
  cmd=['qemu-system-x86_64','-kernel',built['kernel'],'-append','console=ttyS0,115200 earlyprintk=serial,ttyS0,115200 keep_bootcon printk.time=1 panic=-1 efi=noruntime nokaslr']
  with launch(cmd,root,profile='small',lock_held=True)as vm:
   result['launcher']=str(root/'launcher.json');deadline=time.monotonic()+90
   while True:
    text=(root/'eval-boot.log').read_text(errors='replace')
    # Serial files may end halfway through a printk. Require the complete
    # final field and newline before parsing or ending the healthy guest.
    match=re.search(r'M3_CAPTURE_READY ([^\r\n]*\brm_linked=1)\r?\n',text)
    if match:break
    if vm.poll()is not None:raise RuntimeError('M3 producer guest exited; see eval-boot.log')
    if time.monotonic()>deadline:raise TimeoutError('90s M3 producer gate')
    if'Kernel panic'in text or'L1_RM_PROBE_FAIL'in text:raise RuntimeError('M3 producer fault before capture marker')
    time.sleep(.05)
   fields=dict(x.split('=',1)for x in match.group(1).split());result['capture']=fields
   assert int(fields['dropped'])==0 and int(fields['exhaustions'])==0,fields
   assert'L1_REPLAY_PERSISTENT_PASS words=32 first=7 last=100'in text,'Existing integer cubin did not pass'
   vm.verify();size=int(fields['bytes']);address=int(fields['tape'],16);assert 0<size<=512<<20
   previous=vm.qmp_socket.gettimeout();vm.qmp_socket.settimeout(60)
   try:vm.qmp('pmemsave',dict(val=address,size=size,filename=str(root/'tape.bin')))
   finally:vm.qmp_socket.settimeout(previous)
   assert(root/'tape.bin').stat().st_size==size
   result.update(pass_=True,words_checked=32,kernel_sha256=built['kernel_sha256'])
 except BaseException as e:result['error']=repr(e)
 finally:
  result['faults']=[x for x in text.splitlines()if'Xid ('in x or'Graphics Exception'in x or'L1_REPLAY_RETAIN'in x]
  result['vendor_after']=hex(vendor());result['end']=time.time()
  if result['vendor_after']=='0xffff':STOP.write_text('hw M3 vendor 0xffff; last guest '+str(root)+'\n')
  save(root/'done.json',result)
 return result

def run(job):
 result=dict(pass_=False,start=time.time(),role='M3 full-RM fixed-physical capture pair',checkpoint_a=False)
 try:
  BUILD.unlink(missing_ok=True)
  with(job/'build.log').open('wb')as log:
   subprocess.run(['taskset','-c','20-23',sys.executable,str(HERE/'build.py')],stdout=log,stderr=subprocess.STDOUT,check=True,timeout=600)
  assert json.loads(BUILD.read_text())['pass_'],'M3 CPU capture build failed'
  for label in ['a','b']:
   root=job/label;root.mkdir()
   subprocess.run(['flock','/workspaces/gpu.lock',sys.executable,str(HERE/'capture.py'),'guest',str(root)],cwd=REPO,check=True)
   row=json.loads((root/'done.json').read_text());result[label]=row
   if row['vendor_after']=='0xffff':raise RuntimeError('GPU vendor 0xffff')
   if row['faults']or not row['pass_']:
    # Failed QEMU is gone and its flock released. A stock CUDA health guest
    # decides whether recovery is needed; an Xid alone never stops other lanes.
    sys.path.insert(0,str(REPO/'serve/hw'));import remap
    try:result['health']=remap.health(job)
    except BaseException:
     STOP.write_text('hw M3 stock CUDA health failed; last capture '+str(root)+'\n');raise
   assert row['pass_'],row.get('error')
  subprocess.run([sys.executable,str(HERE/'diff.py'),str(job/'a/tape.bin'),str(job/'b/tape.bin'),'--output',str(job/'comparison.json')],check=True)
  result['comparison']=json.loads((job/'comparison.json').read_text());result['pass_']=True
 except BaseException as e:result['error']=repr(e)
 finally:result['end']=time.time();save(job/'done.json',result)

def submit(job):
 job=job.resolve();assert job.is_relative_to(BASE);job.mkdir(exist_ok=False)
 try:
  with(BASE/'queue.lock').open('a')as lock:
   fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);source=job/'source';source.mkdir()
   archive=subprocess.Popen(['git','archive','HEAD','serve/eval/guest.py','serve/hw/m3','serve/hw/remap.py','serve/hw/disk.py'],cwd=REPO,stdout=subprocess.PIPE);subprocess.run(['tar','-xf','-','-C',str(source)],stdin=archive.stdout,check=True);archive.stdout.close();assert archive.wait()==0
   dest=source/'serve/hw/m3';dest.mkdir(exist_ok=True)
   for p in HERE.iterdir():
    if p.suffix in('.py','.c','.h','.md'):shutil.copyfile(p,dest/p.name)
   with(job/'job.log').open('wb')as log:
    child=subprocess.Popen([sys.executable,str(dest/'capture.py'),'run',str(job)],stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True,pass_fds=(lock.fileno(),))
   save(job/'queued.json',dict(pid=child.pid,marker=str(job/'done.json')));print(job/'done.json')
 except BaseException as e:save(job/'done.json',dict(pass_=False,error=repr(e)));raise
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['submit','run','guest']);p.add_argument('job',type=Path);a=p.parse_args()
 if a.action=='submit':submit(a.job)
 elif a.action=='run':run(a.job)
 else:guest(a.job)
