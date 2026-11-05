#!/usr/bin/env python3
"""Each GPU guest is automatically re-executed under the shared flock."""
import argparse,hashlib,json,os,re,shutil,socket,subprocess,sys,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('mode',choices=['cpu','keep','shutdown','probe','continuous','gap','teardown']);p.add_argument('--corrupt',action='store_true');p.add_argument('--locked',action='store_true');p.add_argument('--output',required=True);a=p.parse_args()
if a.mode!='cpu' and not a.locked:
 os.execvp('flock',['flock','/workspaces/gpu.lock',sys.executable,__file__,*sys.argv[1:],'--locked'])
base=Path('/workspaces/kexec');work=base/'resident';run=Path(a.output);run.mkdir(parents=True,exist_ok=False)
devices=['0000:02:00.0','0000:02:00.1','0000:00:0d.0','0000:00:0d.2']
def vendor():return Path('/sys/bus/pci/devices/0000:02:00.0/vendor').read_text().strip()
assert vendor()=='0x10de' and not (base/'GPU_NEEDS_HOST_REBOOT').exists()
gpu=a.mode!='cpu';qmp=run/'qmp.sock';variables=run/'vars.fd';shutil.copyfile('/usr/share/OVMF/OVMF_VARS_4M.fd',variables)
cmd=['qemu-system-x86_64','-machine','q35,accel=kvm','-cpu','host,host-phys-bits=on','-global','q35-pcihost.pci-hole64-size=128G','-m','16384' if gpu else '4096','-smp','4','-nodefaults','-display','none','-serial','stdio','-no-reboot','-net','none','-monitor','none','-qmp',f'unix:{qmp},server=on,wait=off','-drive','if=pflash,format=raw,unit=0,file=/usr/share/OVMF/OVMF_CODE_4M.fd,readonly=on','-drive',f'if=pflash,format=raw,unit=1,file={variables}','-kernel',str(base/('build-stock-live/arch/x86/boot/bzImage'if a.mode in ('continuous','gap','teardown')else'build-stock/arch/x86/boot/bzImage')),'-initrd',str(work/'init.cpio.gz'),'-drive',f'if=none,id=payload,format=raw,file={base}/request-state/payload.ext4,readonly=on','-device','virtio-blk-pci,drive=payload','-drive',f'if=none,id=handoff,format=raw,file={work}/target.ext4,readonly=on','-device','virtio-blk-pci,drive=handoff']
append='console=ttyS0 earlyprintk=serial,ttyS0,115200 keep_bootcon printk.time=1 kho=on efi=noruntime panic=-1 nokaslr reserve_mem=1M:2M:modelos-live kho_scratch='+('512M,512M,0'if gpu else'512M,0,0')
if gpu:
 append+=' live_gpu=1 firmware_class.path=/payload'
 if a.mode in ('keep','probe','continuous','gap'):append+=' live_keep=1'
 if a.mode in ('probe','continuous','gap','teardown'):append+=' live_probe=1'
 if a.mode in ('continuous','teardown'):append+=' modelos_keep_gpu_master'
 for dev in devices:cmd+=['-device','vfio-pci,host='+dev]
if a.corrupt:append+=' live_corrupt=1'
cmd+=['-append',append]
r=dict(mode=a.mode,corrupt=a.corrupt,command=cmd,before_vendor=vendor(),target_sha256=hashlib.sha256((work/'disk/target').read_bytes()).hexdigest(),initrd_sha256=hashlib.sha256((work/'init.cpio.gz').read_bytes()).hexdigest(),markers={})
log=run/'boot.log';start=time.monotonic()
markers=['KEXEC_LIVE_QUIESCE_BEGIN','KEXEC_LIVE_PARKED','KEXEC_LIVE_PUBLISHED','KEXEC_EXEC_BEGIN','KEXEC_NVIDIA_SHUTDOWN','KEXEC_LIVE_QUARANTINE','KEXEC_LIVE_RAM','KEXEC_LIVE_PCI','KEXEC_LIVE_TOKEN','KEXEC_LIVE_GPU_PASS','KEXEC_LIVE_CPU_PASS','KEXEC_LIVE_TIMEOUT','KEXEC_LIVE_REJECT','MODELOS_READY']
def quit_vm():
 with socket.socket(socket.AF_UNIX)as s:
  s.settimeout(10);s.connect(str(qmp));f=s.makefile('rwb',buffering=0);json.loads(f.readline())
  for name in ['qmp_capabilities','quit']:
   f.write((json.dumps({'execute':name})+'\n').encode())
   while True:
    reply=json.loads(f.readline())
    if 'return'in reply:break
    if 'error'in reply:raise RuntimeError(reply['error'])
with log.open('w',buffering=1)as f:
 vm=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
 try:
  while vm.poll()is None and time.monotonic()-start<420:
   text=log.read_text(errors='replace');now=time.monotonic()-start
   for m in markers:
    if m in text:r['markers'].setdefault(m,now)
   if any(m in text for m in ['MODELOS_READY','Kernel panic','KEXEC_LIVE_SETUP_FAIL']):break
   time.sleep(.1)
  if vm.poll()is None:quit_vm()
  r['qemu_exit']=vm.wait(timeout=15)
 except BaseException as e:
  r['error']=repr(e)
  if vm.poll()is None:vm.kill()
  r['qemu_exit']=vm.wait(timeout=15)
time.sleep(3);r['after_vendor']=vendor();r['wall_seconds']=time.monotonic()-start
if r['after_vendor']=='0xffff':(base/'GPU_NEEDS_HOST_REBOOT').write_text('resident handoff: GPU vendor 0xffff; stop GPU work\n')
text=log.read_text(errors='replace');r['observed']=[list(map(int,m))for m in re.findall(r'KEXEC_LIVE_TOKEN index=(\d+) token=(\d+) expected=(\d+) error=(\d+)',text)]
gold=json.loads(Path('/workspaces/repository/docs/minimal-serve/reference.json').read_text())['cases'][0]['output_ids']
expected=[[i,gold[i],gold[i],0]for i in range(8,16)]
r['ram_validated']=bool(re.search(r'KEXEC_LIVE_RAM samples=4096 bad=0 unreserved=0 kho_boot=1',text))
r['gpu_continued']='KEXEC_LIVE_GPU_PASS'in text and r['observed']==expected
r['rejected']='KEXEC_LIVE_REJECT'in text
r['pass']=(r['gpu_continued']if gpu else 'KEXEC_LIVE_CPU_PASS'in text)and r['ram_validated'] and r['qemu_exit']==0 and r['after_vendor']=='0x10de'
if a.corrupt:r['control_pass']=r['rejected']and 'bad=1 unreserved=0'in text and not r['gpu_continued']and r['qemu_exit']==0
for name,begin,end in [('kexec_first_token_seconds','KEXEC_EXEC_BEGIN','KEXEC_LIVE_TOKEN'),('pause_first_token_seconds','KEXEC_LIVE_QUIESCE_BEGIN','KEXEC_LIVE_TOKEN')]:
 if begin in r['markers']and end in r['markers']:r[name]=r['markers'][end]-r['markers'][begin]
r['timing']='host monotonic, 100ms polling; mechanism evidence, not steady-state or best-OS performance'
(run/'result.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2),flush=True)
raise SystemExit(0 if r['pass']or r.get('control_pass')else 1)
