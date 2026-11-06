#!/usr/bin/env python3
"""Queue bounded scratch-VMM diagnostics through the plan-v2 launcher."""
import argparse,fcntl,json,os,re,shutil,subprocess,sys,time
from pathlib import Path
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1];BASE=Path('/workspaces/hw');BUILD=BASE/'remap-native'
sys.path.insert(0,str(REPO));from serve.eval.guest import launch,vendor,STOP
from disk import initrd,qemu

def save(path,value):path.write_text(json.dumps(value,indent=2)+'\n')
def rows(text):
 result=[]
 for line in text.splitlines():
  if'HW_REMAP_RM 'in line:result.append(dict(part.split('=',1)for part in line.split('HW_REMAP_RM ',1)[1].split()if'='in part))
 return result

def guest(job,kind):
 root=job/kind;root.mkdir(exist_ok=True);result=dict(pass_=False,start=time.time(),kind=kind,diagnostic=True);vm=None;text=''
 try:
  if kind=='native':
   built=json.loads((BUILD/'done.json').read_text());assert built['pass_'],built
   command=['qemu-system-x86_64','-kernel',built['kernel'],'-append','console=ttyS0,115200 earlyprintk=serial,ttyS0,115200 keep_bootcon panic=-1 efi=noruntime ip=10.0.2.15::10.0.2.2:255.255.255.0:modelos:eth0:off']
  else:command=qemu(root)
  with launch(command,root,profile='small',lock_held=True)as vm:
   deadline=time.monotonic()+75
   while True:
    text=(root/'eval-boot.log').read_text(errors='replace')
    if kind=='linux'and(root/'ready').exists()and not(root/'go').exists():vm.verify();(root/'go').touch()
    ready='HW_REMAP_NATIVE_READY 'in text if kind=='native'else(root/'complete.json').exists()
    if ready:break
    if vm.poll()is not None:raise RuntimeError('Guest exited before audit marker')
    if time.monotonic()>deadline:raise TimeoutError('75s remap guest')
    time.sleep(.05)
   if kind=='native':vm.verify();raw=text
   else:
    assert json.loads((root/'complete.json').read_text())['cuda_exit']==0,'CUDA probe failed'
    raw=(root/'rm.log').read_text()
    if not(job/'owner-only').exists():result['cuda']=json.loads((root/'cuda-remap.json').read_text())
   result['rm']=rows(raw);result['pass_']=sum(r['stage']=='complete'for r in result['rm'])==3
   if(job/'owner-only').exists():
    owner=next(line for line in raw.splitlines()if line.startswith('HW_REMAP_OWNER '));result['owner']=dict(part.split('=',1)for part in owner.split()[1:]);result['pass_']=result['owner']['status']=='0'
 except BaseException as e:result['error']=repr(e)
 finally:
  result['faults']=[line for line in text.splitlines()if'Xid ('in line or'Graphics Exception'in line]
  result['vendor_after']=hex(vendor());result['end']=time.time()
  if result['vendor_after']=='0xffff':STOP.write_text('hw scratch remap: real vendor 0xffff, last guest '+str(root)+'\n')
  save(root/'guest-done.json',result)
 return result

def health(job):
 # Another short stock guest after VFIO reset; no existing guest is resumed.
 root=job/'health';root.mkdir();libs='/workspaces/venvs/perf-sglang/lib/python3.12/site-packages'
 script=f'''set -eu
export LD_LIBRARY_PATH={libs}/nvidia/cu13/lib:{libs}/torch/lib:/usr/lib
/workspaces/venvs/perf-sglang/bin/python - <<'PY'
import torch,json
from pathlib import Path
a=torch.full((32,32),2.,device='cuda');b=torch.full((32,32),3.,device='cuda');c=a@b
torch.cuda.synchronize();assert torch.equal(c.cpu(),torch.full((32,32),192.))
Path('{root}/health.json').write_text(json.dumps({{'pass_':True}}))
PY
'''
 initrd(root,script,['failover','net_failover','virtio_net'],driver=True,network='10.0.2.15/24')
 with open('/workspaces/gpu.lock','a')as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  with launch(qemu(root),root,profile='small',lock_held=True)as vm:
   deadline=time.monotonic()+90
   while not(root/'health.json').exists():
    if vm.poll()is not None or time.monotonic()>deadline:raise RuntimeError('Stock CUDA health failed')
    time.sleep(.1)
 result=json.loads((root/'health.json').read_text())
 # QEMU has exited. These per-job initrds contain the same large driver files;
 # keep the small health witness and regenerate the initrd if needed again.
 if result.get('pass_') and root.resolve().is_relative_to(BASE):
  (root/'init.cpio.gz').unlink(missing_ok=True)
  shutil.rmtree(root/'init-root')
 return result

def run(job,resume=None):
 result=dict(pass_=False,start=time.time(),diagnostic=True,boundary='quiescent scratch GPU VA alias replacement, API-return timing; no model/throughput; shared small profile, no host changes')
 try:
  owner_only=(job/'owner-only').exists();deadline=time.monotonic()+600
  if owner_only:result['boundary']='read-only GPU_GET_INFO_V2 split-VA owner query on stock Linux; no mappings, model, kernels or throughput'
  while not owner_only and not(BUILD/'done.json').exists():
   if time.monotonic()>deadline:raise TimeoutError('CPU-only private audit link')
   time.sleep(.2)
  if not owner_only:assert json.loads((BUILD/'done.json').read_text())['pass_'],'Private audit build failed'
  kinds=['linux']if owner_only else['linux','native']
  if resume:
   previous=json.loads((resume/'done.json').read_text());assert previous['linux']['pass_']
   result['linux']=previous['linux'];result['linux_reused_from']=str(resume);kinds=['native']
  for kind in kinds:
   subprocess.run(['flock','/workspaces/gpu.lock',sys.executable,str(HERE/'remap.py'),'guest',str(job),'--kind',kind],cwd=REPO,check=True)
   row=json.loads((job/kind/'guest-done.json').read_text());result[kind]=row
   if row['vendor_after']=='0xffff':raise RuntimeError('Real vendor 0xffff')
   if row['faults']:
    try:result['health']=health(job)
    except BaseException:
     STOP.write_text('hw remap stock health failed; last guest '+str(job/kind)+'\n');raise
   if not row['pass_']:raise RuntimeError(kind+' scratch remap incomplete')
  result['pass_']=True
 except BaseException as e:result['error']=repr(e)
 finally:result['end']=time.time();save(job/'done.json',result)

def submit(job,resume=None,owner_only=False):
 assert job.resolve().is_relative_to(BASE);job.mkdir(exist_ok=False)
 if owner_only:(job/'owner-only').touch()
 with(BASE/'queue.lock').open('a')as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);source=job/'source';source.mkdir()
  archive=subprocess.Popen(['git','archive','HEAD','serve'],cwd=REPO,stdout=subprocess.PIPE);subprocess.run(['tar','-xf','-','-C',str(source)],stdin=archive.stdout,check=True);archive.stdout.close();assert archive.wait()==0
  for name in ['remap.py','remap-cuda.py','remap-rm.h','remap-rm.c']:shutil.copyfile(HERE/name,source/'serve/hw'/name)
  if not resume:
   linux=job/'linux';linux.mkdir();shutil.copyfile(BASE/'remap-rm',linux/'rm-probe');(linux/'rm-probe').chmod(0o755)
   script=f'''set -u
 export LD_LIBRARY_PATH=/usr/lib HW_RUN={linux}
 touch {linux}/ready
 while [ ! -f {linux}/go ]; do sleep 0.05; done
 {linux}/rm-probe {'--owner-only'if owner_only else''} > {linux}/rm.log 2>&1
 rm_rc=$?
 {'true'if owner_only else'/usr/bin/python3 '+str(source)+'/serve/hw/remap-cuda.py'} > {linux}/cuda.log 2>&1
 cuda_rc=$?
 printf '{{"rm_exit":%d,"cuda_exit":%d}}\\n' "$rm_rc" "$cuda_rc" > {linux}/complete.json
 '''
   initrd(linux,script,['failover','net_failover','virtio_net'],driver=True,network='10.0.2.15/24')
  command=[sys.executable,str(source/'serve/hw/remap.py'),'run',str(job)]
  if resume:command+=['--resume-linux-job',str(resume.resolve())]
  with(job/'job.log').open('wb')as log:
   child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True,pass_fds=(lock.fileno(),))
  save(job/'queued.json',dict(pid=child.pid,marker=str(job/'done.json')));print(job/'done.json')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['submit','run','guest']);p.add_argument('job',type=Path);p.add_argument('--kind',choices=['linux','native']);p.add_argument('--resume-linux-job',type=Path);p.add_argument('--owner-only',action='store_true');a=p.parse_args()
 if a.action=='submit':submit(a.job,a.resume_linux_job,a.owner_only)
 elif a.action=='run':run(a.job,a.resume_linux_job)
 else:guest(a.job,a.kind)
