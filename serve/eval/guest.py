#!/usr/bin/env python3
"""Frozen ModelOS evaluation launcher, docs/osdi/plan.md v2.

with launch(old_qemu_argv, run_dir, profile='small', lock_held=True) as vm:
    # Direct TCP: vm.host == 10.0.2.15; guest ports have no host forwarding.
    with vm.client_affinity(): ...

The caller owns readiness, requests and result markers. This module owns the
GPU reservation (unless explicitly already held), QEMU, tap and affinities.
"""
import argparse,contextlib,fcntl,ipaddress,json,os,shutil,signal,socket,subprocess,threading,time
from pathlib import Path

HOST_CPUS=set(range(20,24));PROFILES={'small':8,'offload':20,'cpu-only':4}
DEVICES=('0000:02:00.0','0000:02:00.1','0000:00:0d.0','0000:00:0d.2')
DEFAULT_DISK=Path('/var/tmp/modelos-disk-tier/pack-iq3_s-ed59f920.raw')
FIRMWARE=Path('/workspaces/serve/toolchain/usr/share/OVMF')
STOP=Path('/workspaces/logs/gpu-serve/GPU_NEEDS_HOST_REBOOT')
class SetupError(RuntimeError):pass

def vendor():
 with Path('/sys/bus/pci/devices/0000:02:00.0/config').open('rb',buffering=0)as f:
  value=f.read(2)
 if len(value)!=2:raise SetupError('Cannot read real GPU PCI vendor')
 return int.from_bytes(value,'little')

@contextlib.contextmanager
def client_affinity():
 previous={}
 for task in Path('/proc/self/task').iterdir():
  try:
   tid=int(task.name);previous[tid]=os.sched_getaffinity(tid);os.sched_setaffinity(tid,HOST_CPUS)
  except ProcessLookupError:pass
 try:yield
 finally:
  fallback=previous.get(os.getpid(),set(range(24)))
  for task in Path('/proc/self/task').iterdir():
   try:os.sched_setaffinity(int(task.name),previous.get(int(task.name),fallback))
   except ProcessLookupError:pass

def normalize(command):
 """Keep only boot payload/shares from an old argv; strip all setup policy."""
 if command and Path(command[0]).name=='taskset':command=command[3:]
 result=[];disk=None;i=1
 while i<len(command):
  key=command[i]
  if key in ('-S','-no-reboot','-nodefaults'):i+=1;continue
  if i+1>=len(command):raise SetupError('Unsupported argument without value: '+key)
  value=command[i+1];i+=2
  if key in ('-machine','-accel','-cpu','-smp','-m','-display','-monitor','-serial','-net','-netdev','-qmp'):continue
  if key=='-global'and value.startswith('q35-pcihost.pci-hole64-size='):continue
  if key=='-object'and value.startswith('iothread,'):continue
  if key=='-drive':
   if 'if=pflash'in value:continue
   fields=dict(part.split('=',1)for part in value.split(',')if'='in part)
   if fields.get('format')!='raw':raise SetupError('Timing disk must be raw')
   if disk is not None:raise SetupError('Use one timing disk; additional boot devices need an explicit adapter')
   disk=Path(fields['file']);continue
  if key=='-device'and value.startswith(('vfio-pci,','virtio-net-pci,','virtio-blk-pci,')):continue
  if key not in ('-kernel','-initrd','-append','-virtfs','-device','-global','-fw_cfg','-smbios'):
   raise SetupError('Setup option is not a boot payload: '+key)
  if key=='-device'and not value.startswith('loader,'):raise SetupError('Only immutable loader devices may be added')
  result.extend([key,value])
 return result,disk

class Guest:
 host='10.0.2.15'
<<<<<<< Updated upstream
 def __init__(self,command,run_dir,profile='small',timing_disk=None,lock_held=False,gpu=True,guest_host='10.0.2.15',tap_host='10.0.2.2/24'):
  if profile not in PROFILES:raise SetupError('Profile must be small or offload')
  self.gpu=gpu;self.host=str(ipaddress.IPv4Address(guest_host));self.tap_host=str(ipaddress.IPv4Interface(tap_host))
  if ipaddress.IPv4Address(self.host) not in ipaddress.IPv4Interface(self.tap_host).network:raise SetupError('Guest and tap must share a subnet')
=======
 def __init__(self,command,run_dir,profile='small',timing_disk=None,lock_held=False):
  if profile not in PROFILES:raise SetupError('Unknown guest profile')
  self.cpu_only=profile=='cpu-only'
>>>>>>> Stashed changes
  self.run_dir=Path(run_dir).resolve();self.run_dir.mkdir(parents=True,exist_ok=True)
  if not self.run_dir.is_relative_to('/workspaces'):raise SetupError('Guest artifacts must stay under /workspaces')
  self.payload,old_disk=normalize(list(map(str,command)));self.disk=Path(timing_disk or old_disk or DEFAULT_DISK).resolve()
  if (not self.cpu_only)and(not self.disk.is_relative_to('/var/tmp/modelos-disk-tier')or not self.disk.is_file()):raise SetupError('Timing disk must be an existing raw image on local NVMe, not /workspaces')
  self.profile=profile;self.vcpus=PROFILES[profile];self.lock_held=lock_held
  self.process=None;self.tap=None;self.tap_created=False;self.guard=None;self.log=None;self.qmp_socket=None;self.qmp_file=None
  self.stop=threading.Event();self.watcher=None;self.original={};self.cpu_tids=set();self.mutex=threading.RLock();self.closed=False;self.signal_handlers={}
  self.record=dict(gpu=gpu,tap_host=self.tap_host,plan='docs/osdi/plan.md v2',profile=profile,memory_mib=32768,vcpu_host_cpus=list(range(self.vcpus)),io_host_cpus=sorted(HOST_CPUS),network='tap/vhost-net; direct guest TCP; no SLIRP',host=self.host,timing_disk=str(self.disk),vcpus=[],io_threads={},vhost_threads={},start_ns=time.time_ns())
 @property
 def http_socket(self):return self.run_dir/'cpu-http.sock'
 @property
 def pid(self):return self.process.pid
 @property
 def args(self):return self.record['command']
 def save(self):
  with self.mutex:
   tmp=self.run_dir/'launcher.next';tmp.write_text(json.dumps(self.record,indent=2)+'\n');tmp.replace(self.run_dir/'launcher.json')
 def qmp(self,execute,arguments=None):
  body={'execute':execute}
  if arguments is not None:body['arguments']=arguments
  self.qmp_file.write((json.dumps(body)+'\n').encode())
  while True:
   line=self.qmp_file.readline()
   if not line:raise SetupError('QMP closed')
   reply=json.loads(line)
   if'error'in reply:raise SetupError(str(reply['error']))
   if'return'in reply:return reply['return']
 def pin(self,tid,cpus):
  if tid not in self.original:self.original[tid]=os.sched_getaffinity(tid)
  os.sched_setaffinity(tid,cpus)
  actual=os.sched_getaffinity(tid)
  if actual!=set(cpus):raise SetupError(f'Affinity blocked for TID {tid}: {sorted(actual)}, need {sorted(cpus)}')
 def host_threads(self):
  """Pin late QEMU workers and kernel vhost workers, not just the main loop."""
  try:
   for task in Path(f'/proc/{self.pid}/task').iterdir():
    tid=int(task.name)
    if tid in self.cpu_tids:continue
    self.pin(tid,HOST_CPUS);name=(task/'comm').read_text().strip()
    row=dict(name=name,cpus=sorted(os.sched_getaffinity(tid)))
    # Modern vhost workers are CLONE_THREAD tasks inside QEMU. Their comm
    # suffix uses the host PID, which differs from this PID namespace.
    target='vhost_threads' if name.startswith('vhost-') else 'io_threads'
    self.record[target][str(tid)]=row
   # Older kernels create separate vhost processes with the local PID name.
   for task in (() if self.record['vhost_threads'] else Path('/proc').iterdir()):
    if not task.name.isdecimal():continue
    try:
     name=(task/'comm').read_text().strip()
     if name!=f'vhost-{self.pid}':continue
     tid=int(task.name);self.pin(tid,HOST_CPUS);self.record['vhost_threads'][str(tid)]=dict(name=name,cpus=sorted(os.sched_getaffinity(tid)))
    except (FileNotFoundError,ProcessLookupError):continue
  except (FileNotFoundError,ProcessLookupError):pass
 def monitor(self):
  while not self.stop.wait(.1):
   try:
    with self.mutex:self.host_threads();self.save()
   except BaseException as e:
    self.record['affinity_error']=repr(e);self.save();return
 def start(self):
  try:
   allowed=os.sched_getaffinity(0);need=HOST_CPUS|set(range(self.vcpus))
   if not need<=allowed:raise SetupError(f'Workspace cpuset allows {sorted(allowed)}; profile requires {sorted(need)}')
   for path in (['/dev/kvm']if self.cpu_only else ['/dev/kvm','/dev/vhost-net','/dev/net/tun']):
    if not os.access(path,os.R_OK|os.W_OK):raise SetupError('Workspace needs read/write '+path)
<<<<<<< Updated upstream
   if self.gpu and not self.lock_held:
    self.guard=open('/workspaces/gpu.lock','a');fcntl.flock(self.guard,fcntl.LOCK_EX)
   if self.gpu and (STOP.exists()or vendor()!=0x10de):raise SetupError('GPU stop condition; real PCI vendor invalid or shared recovery marker')
   if os.environ.get('MODELOS_EVAL_FINAL')=='1'and float(Path('/proc/loadavg').read_text().split()[0])>=.5:
    raise SetupError('Final-run load gate: load1 must be below 0.5 before every guest')
   self.tap=f'mev{os.getpid():x}'[:15]
   subprocess.run(['ip','tuntap','add','dev',self.tap,'mode','tap'],check=True)
   self.tap_created=True
   subprocess.run(['ip','addr','add',self.tap_host,'dev',self.tap],check=True)
   subprocess.run(['ip','link','set',self.tap,'up'],check=True)
   shutil.copyfile(FIRMWARE/'OVMF_VARS_4M.fd',self.run_dir/'eval-vars.fd')
=======
   if not self.cpu_only and not self.lock_held:
    self.guard=open('/workspaces/gpu.lock','a');fcntl.flock(self.guard,fcntl.LOCK_EX)
   if not self.cpu_only and(STOP.exists()or vendor()!=0x10de):raise SetupError('GPU stop condition; real PCI vendor invalid or shared recovery marker')
   if os.environ.get('MODELOS_EVAL_FINAL')=='1'and float(Path('/proc/loadavg').read_text().split()[0])>=.5:
    raise SetupError('Final-run load gate: load1 must be below 0.5 before every guest')
   if not self.cpu_only:
    self.tap=f'mev{os.getpid():x}'[:15]
    subprocess.run(['ip','tuntap','add','dev',self.tap,'mode','tap'],check=True)
    self.tap_created=True
    subprocess.run(['ip','addr','add','10.0.2.2/24','dev',self.tap],check=True)
    subprocess.run(['ip','link','set',self.tap,'up'],check=True)
    shutil.copyfile(FIRMWARE/'OVMF_VARS_4M.fd',self.run_dir/'eval-vars.fd')
>>>>>>> Stashed changes
   qmp=self.run_dir/'eval-qmp.sock';qmp.unlink(missing_ok=True)
   self.command=['qemu-system-x86_64','-machine','q35,accel=kvm','-cpu','host,host-phys-bits=on','-global','q35-pcihost.pci-hole64-size=128G','-smp',f'{self.vcpus},sockets=1,cores={self.vcpus},threads=1','-m','32768','-nodefaults','-display','none','-serial','stdio','-no-reboot','-monitor','none','-qmp',f'unix:{qmp},server=on,wait=off',
    '-netdev',f'tap,id=eval-net,ifname={self.tap},script=no,downscript=no,vhost=on','-device','virtio-net-pci,netdev=eval-net',
    '-object','iothread,id=eval-disk-io','-drive',f'if=none,id=eval-disk,format=raw,cache=none,aio=io_uring,readonly=on,file={self.disk}','-device','virtio-blk-pci,drive=eval-disk,iothread=eval-disk-io,num-queues=4,queue-size=1024',
    '-drive',f'if=pflash,format=raw,unit=0,file={FIRMWARE}/OVMF_CODE_4M.fd,readonly=on','-drive',f'if=pflash,format=raw,unit=1,file={self.run_dir}/eval-vars.fd',*self.payload]
<<<<<<< Updated upstream
   for device in (DEVICES if self.gpu else ()):self.command+=['-device','vfio-pci,host='+device]
=======
   if self.cpu_only:
    # A CPU qualification guest never probes/reserves PCI hardware or gpu.lock.
    # BIOS exercises the Linux boot protocol without requiring an EFI runtime.
    self.http_socket.unlink(missing_ok=True)
    self.command=['qemu-system-x86_64','-machine','q35,accel=kvm','-cpu','host,x2apic=off','-smp',str(self.vcpus),'-m','2048','-nodefaults','-display','none','-serial','stdio','-no-reboot','-monitor','none','-qmp',f'unix:{qmp},server=on,wait=off',
     '-chardev',f'socket,id=cpu-http,path={self.http_socket},server=on,wait=off','-serial','chardev:cpu-http',*self.payload]
    if timing := (self.disk if self.disk.is_file() else None):
     self.command+=['-drive',f'if=none,id=eval-disk,format=raw,readonly=on,file={timing}','-device','virtio-blk-pci,drive=eval-disk,disable-modern=on']
    self.record.update(memory_mib=2048,network='none; HTTP fixture over COM2',host=None,http_socket=str(self.http_socket),gpu_passthrough=False,gpu_lock=False,firmware='QEMU BIOS')
   else:
    for device in DEVICES:self.command+=['-device','vfio-pci,host='+device]
>>>>>>> Stashed changes
   # Preboot only: the parent/lock owner keeps running. No active GPU process
   # is suspended. CPUs are released immediately after their initial pinning.
   self.command+=['-S'];execution=['taskset','-c','20-23',*self.command]
   self.record.update(command=execution,qemu_argv=self.command,tap=self.tap,loadavg=Path('/proc/loadavg').read_text().strip());self.save()
   self.log=(self.run_dir/'eval-boot.log').open('wb')
   self.process=subprocess.Popen(execution,stdin=subprocess.DEVNULL,stdout=self.log,stderr=subprocess.STDOUT)
   deadline=time.monotonic()+20
   while not qmp.exists():
    if self.process.poll()is not None:raise SetupError('QEMU exited before QMP; see eval-boot.log')
    if time.monotonic()>deadline:raise SetupError('QMP initialization timed out')
    time.sleep(.01)
   self.qmp_socket=socket.socket(socket.AF_UNIX);self.qmp_socket.settimeout(180);self.qmp_socket.connect(str(qmp));self.qmp_file=self.qmp_socket.makefile('rwb',buffering=0);json.loads(self.qmp_file.readline());self.qmp('qmp_capabilities')
   # QMP greets early, but capabilities wait until immutable loader payloads
   # have been read. This is startup only; the guest has not executed yet.
   self.qmp_socket.settimeout(10)
   cpus=self.qmp('query-cpus-fast')
   if len(cpus)!=self.vcpus:raise SetupError('QEMU did not create the required vCPU count')
   for cpu in cpus:
    index=cpu['cpu-index'];tid=cpu['thread-id'];self.cpu_tids.add(tid);self.pin(tid,{index});self.record['vcpus'].append(dict(index=index,tid=tid,cpus=sorted(os.sched_getaffinity(tid))))
   self.host_threads();self.qmp('cont');self.record['pinned_before_boot']=True;self.save()
   self.watcher=threading.Thread(target=self.monitor,daemon=True);self.watcher.start()
   if threading.current_thread()is threading.main_thread():
    def interrupted(signum,frame):
     old=self.signal_handlers.get(signum);self.close()
     if callable(old):old(signum,frame)
     raise SystemExit(128+signum)
    for number in (signal.SIGINT,signal.SIGTERM):self.signal_handlers[number]=signal.getsignal(number);signal.signal(number,interrupted)
   return self
  except BaseException as e:
   self.record['error']=repr(e);self.close();raise
 @contextlib.contextmanager
 def client_affinity(self):
  with client_affinity():yield
 def verify(self):
  """Call after guest NIC readiness, before measuring a request."""
  with self.mutex:
   self.host_threads()
   if self.record.get('affinity_error'):raise SetupError(self.record['affinity_error'])
   if not self.cpu_only and not self.record['vhost_threads']:raise SetupError('No vhost worker visible in the Workspace /proc; need host PID visibility to verify/pin it')
   for row in self.record['vcpus']:
    if os.sched_getaffinity(row['tid'])!={row['index']}:raise SetupError('vCPU affinity changed during boot')
   self.record['vhost_verified']=not self.cpu_only;self.save()
 def poll(self):return self.process.poll()
 def wait(self,timeout=None):
  code=self.process.wait(timeout=timeout);self.close();return code
 def terminate(self):
  if self.process and self.process.poll()is None:self.process.terminate()
 def kill(self):
  if self.process and self.process.poll()is None:self.process.kill()
 def close(self):
  if self.closed:return
  self.closed=True;self.stop.set()
  if threading.current_thread()is threading.main_thread():
   for number,handler in self.signal_handlers.items():signal.signal(number,handler)
  if self.watcher:self.watcher.join(timeout=2)
  for tid,mask in self.original.items():
   try:os.sched_setaffinity(tid,mask)
   except (ProcessLookupError,FileNotFoundError):pass
  if self.process and self.process.poll()is None:
   try:self.qmp('quit')
   except (OSError,ValueError,SetupError):self.process.terminate()
   try:self.process.wait(timeout=15)
   except subprocess.TimeoutExpired:self.process.kill();self.process.wait(timeout=15)
  for f in [self.qmp_file,self.qmp_socket,self.log]:
   if f:f.close()
  removed=True
  if self.tap_created:
   deletion=subprocess.run(['ip','link','del',self.tap],stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
   removed=deletion.returncode==0
   if not removed:self.record['tap_cleanup_error']=deletion.stderr.decode(errors='replace')
  self.record.update(end_ns=time.time_ns(),affinities_restored=True,tap_removed=removed)
  try:
<<<<<<< Updated upstream
   if not self.gpu:
    self.save()
    return
   self.record['vendor_after']=hex(vendor())
   if self.record['vendor_after']=='0xffff':STOP.write_text('Evaluation launcher: GPU vendor 0xffff after VM teardown\n')
=======
   if not self.cpu_only:self.record['vendor_after']=hex(vendor())
   if self.record.get('vendor_after')=='0xffff':STOP.write_text('Evaluation launcher: GPU vendor 0xffff after VM teardown\n')
>>>>>>> Stashed changes
  except OSError as e:self.record['vendor_error']=repr(e)
  self.save()
  if self.guard:self.guard.close()
 def __enter__(self):return self
 def __exit__(self,*args):self.close()

def launch(command,run_dir,profile='small',timing_disk=None,lock_held=False,gpu=True,guest_host='10.0.2.15',tap_host='10.0.2.2/24'):
 return Guest(command,run_dir,profile,timing_disk,lock_held,gpu,guest_host,tap_host).start()

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--profile',choices=PROFILES,required=True);p.add_argument('--run-dir',type=Path,required=True);p.add_argument('--command-json',type=Path,required=True,help='Existing QEMU argv; setup flags are removed, boot payload retained');p.add_argument('--timing-disk',type=Path);p.add_argument('--lock-held',action='store_true');p.add_argument('--no-gpu',action='store_true',help='CPU-only guest: no GPU lock, PCI access or passthrough');p.add_argument('--guest-host',default='10.0.2.15');p.add_argument('--tap-host',default='10.0.2.2/24');p.add_argument('--client',nargs=argparse.REMAINDER);a=p.parse_args()
 with launch(json.loads(a.command_json.read_text()),a.run_dir,a.profile,a.timing_disk,a.lock_held,not a.no_gpu,a.guest_host,a.tap_host)as vm:
  print(json.dumps(dict(pid=vm.pid,host=vm.host,record=str(vm.run_dir/'launcher.json'))),flush=True)
  if a.client:
   with vm.client_affinity():return subprocess.call(a.client,env=dict(os.environ,MODELOS_GUEST_HOST=vm.host))
  return vm.wait()
if __name__=='__main__':raise SystemExit(main())
