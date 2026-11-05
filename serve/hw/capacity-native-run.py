#!/usr/bin/env python3
"""One short native pre-model capacity guest; recover guest-only faults locally."""
import argparse,fcntl,json,os,shutil,socket,subprocess,sys,time
from pathlib import Path
from capacity import vendor,STOP,DEVICES,ROOT,STATE,prepare,guest
HERE=Path(__file__).resolve().parent;BASE=Path('/workspaces/hw');BUILD=BASE/'capacity-native'

def quit(qmp):
 with socket.socket(socket.AF_UNIX)as s:
  s.settimeout(5);s.connect(str(qmp));f=s.makefile('rwb',buffering=0);f.readline()
  f.write(b'{"execute":"qmp_capabilities"}\n')
  while 'return'not in json.loads(f.readline()):pass
  f.write(b'{"execute":"quit"}\n')

def native(job):
 result=dict(pass_=False,start=time.time());vm=None;text=''
 try:
  assert vendor()==0x10de and not STOP.exists(),'GPU stop condition'
  manifest=json.loads((BUILD/'build-done.json').read_text());assert manifest['pass_'],manifest
  firmware=ROOT/'usr/share/OVMF';shutil.copyfile(firmware/'OVMF_VARS_4M.fd',job/'vars.fd');qmp=job/'qmp.sock'
  cmd=['qemu-system-x86_64','-machine','q35,accel=kvm','-cpu','host,host-phys-bits=on','-global','q35-pcihost.pci-hole64-size=128G','-smp','24,sockets=1,cores=24,threads=1','-m','32768','-nodefaults','-display','none','-serial','stdio','-no-reboot','-monitor','none','-net','none','-qmp',f'unix:{qmp},server=on,wait=off','-kernel',manifest['kernel'],'-append','console=ttyS0,115200 earlyprintk=serial,ttyS0,115200 keep_bootcon panic=-1 efi=noruntime nokaslr','-drive',f'if=pflash,format=raw,unit=0,file={firmware}/OVMF_CODE_4M.fd,readonly=on','-drive',f'if=pflash,format=raw,unit=1,file={job}/vars.fd','-drive','if=none,id=weights,format=raw,cache=none,aio=threads,readonly=on,file=/var/tmp/modelos-disk-tier/pack-iq3_s-ed59f920.raw','-device','virtio-blk-pci,drive=weights']
  for d in DEVICES:cmd+=['-device','vfio-pci,host='+d]
  (job/'qemu.json').write_text(json.dumps(cmd))
  with(job/'boot.log').open('wb')as log:
   vm=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL);deadline=time.monotonic()+60
   while vm.poll()is None:
    text=(job/'boot.log').read_text(errors='replace')
    if 'HW_CAPACITY_READY 'in text or'Kernel panic'in text:break
    if time.monotonic()>deadline:raise TimeoutError('Native capacity readiness')
    time.sleep(.1)
   if vm.poll()is None:quit(qmp)
   vm.wait(timeout=20)
  result['pass_']='HW_CAPACITY_READY 'in text and'HW_CAPACITY_RAM 'in text and'Kernel panic'not in text
  result['faults']=[x for x in text.splitlines()if'Xid ('in x or'Graphics Exception'in x]
 except BaseException as e:result['error']=repr(e)
 finally:
  if vm and vm.poll()is None:vm.terminate();vm.wait(timeout=15)
  result['vendor']=hex(vendor())
  if result['vendor']=='0xffff':STOP.write_text('Capacity native vendor 0xffff; host recovery needed\n')
  result['end']=time.time();(job/'guest-done.json').write_text(json.dumps(result,indent=2)+'\n')

def run(job):
 result=dict(pass_=False,start=time.time())
 try:
  if(job/'linux').exists():
   subprocess.run(['flock','/workspaces/gpu.lock',sys.executable,str(HERE/'capacity.py'),'guest',str(job/'linux'),'--mode','lean'],check=True)
   result['linux']=json.loads((job/'linux/lean/done.json').read_text())
  deadline=time.monotonic()+180
  while not(BUILD/'build-done.json').exists():
   if time.monotonic()>deadline:raise TimeoutError('CPU-only measurement build')
   time.sleep(.2)
  subprocess.run(['flock','/workspaces/gpu.lock',sys.executable,str(HERE/'capacity-native-run.py'),'guest',str(job)],check=True)
  result.update(json.loads((job/'guest-done.json').read_text()))
  if result.get('faults')and result.get('vendor')=='0x10de':
   # The failed VM has exited and its flock is released. A stock CUDA gate,
   # not a guest Xid, determines whether the fleet needs a shared stop.
   health=job/'health';health.mkdir();prepare(health)
   script=health/'health.py';script.write_text('''import torch,json,ctypes
from pathlib import Path
torch.backends.cuda.matmul.allow_tf32=False
a=torch.full((32,32),2.,device='cuda');b=torch.full((32,32),3.,device='cuda');c=a@b
torch.cuda.synchronize();assert torch.equal(c.cpu(),torch.full((32,32),192.))
Path(__file__).parent.joinpath('lean/complete.json').write_text(json.dumps({'cuda_health':True}))
ctypes.CDLL(None).reboot(0x4321fedc)
''')
   libs='/workspaces/venvs/perf-sglang/lib/python3.12/site-packages'
   (health/'lean/job.sh').write_text(f'export LD_LIBRARY_PATH={libs}/nvidia/cu13/lib:{libs}/torch/lib:/usr/lib\nexec /workspaces/venvs/perf-sglang/bin/python {script}\n')
   subprocess.run(['flock','/workspaces/gpu.lock',sys.executable,str(HERE/'capacity.py'),'guest',str(health),'--mode','lean'],check=True)
   result['health']=json.loads((health/'lean/done.json').read_text())
   if not result['health']['pass_']:STOP.write_text('Capacity native stock CUDA health failed; host recovery needed\n')
 except BaseException as e:result['error']=repr(e)
 finally:result['end']=time.time();(job/'done.json').write_text(json.dumps(result,indent=2)+'\n')

def submit(job,linux=False):
 assert job.resolve().is_relative_to(BASE);job.mkdir(parents=True,exist_ok=False)
 with(BASE/'queue.lock').open('a')as guard:
  fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB);source=job/'source';source.mkdir()
  for name in ['capacity.py','capacity-probe.c','capacity-native-run.py']:shutil.copyfile(HERE/name,source/name)
  if linux:
   target=job/'linux';target.mkdir();(target/'modes.json').write_text(json.dumps(['lean']));prepare(target)
  with(job/'job.log').open('wb')as log:
   child=subprocess.Popen([sys.executable,str(source/'capacity-native-run.py'),'run',str(job)],stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True,pass_fds=(guard.fileno(),))
  (job/'queued.json').write_text(json.dumps(dict(pid=child.pid,marker=str(job/'done.json'))));print(job/'done.json')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['submit','run','guest']);p.add_argument('job',type=Path);p.add_argument('--linux',action='store_true');a=p.parse_args()
 if a.action=='submit':submit(a.job,a.linux)
 elif a.action=='run':run(a.job)
 else:native(a.job)
