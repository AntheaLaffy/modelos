#!/usr/bin/env python3
"""One locked GPU guest, ordinary Linux preparation and an external TCP client."""
import argparse,hashlib,json,os,re,shutil,socket,subprocess,sys,threading,time
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]/'tcp'))
from client import run as client_run
p=argparse.ArgumentParser();p.add_argument('receiver',choices=['modelos','linux']);p.add_argument('policy',choices=['eager-verbose','eager']);p.add_argument('--variant',choices=['original','leader'],required=True);p.add_argument('--busy-probe',action='store_true');p.add_argument('--output',required=True);p.add_argument('--locked',action='store_true');a=p.parse_args()
if not a.locked:os.execvp('flock',['flock','/workspaces/gpu.lock',sys.executable,__file__,*sys.argv[1:],'--locked'])
b=Path('/workspaces/kexec');w=b/'queue-poll'/a.variant;out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
def vendor():return Path('/sys/bus/pci/devices/0000:02:00.0/vendor').read_text().strip()
assert vendor()=='0x10de'and not(b/'GPU_NEEDS_HOST_REBOOT').exists()
with socket.socket()as probe:probe.bind(('127.0.0.1',0));port=probe.getsockname()[1]
qmp=out/'qmp.sock';variables=out/'vars.fd';shutil.copyfile('/usr/share/OVMF/OVMF_VARS_4M.fd',variables)
source=b/'build-stock-buddy/arch/x86/boot/bzImage';target=w/'target'/a.receiver
args=['qemu-system-x86_64','-machine','q35,accel=kvm','-cpu','host,host-phys-bits=on','-global','q35-pcihost.pci-hole64-size=128G','-m','16384','-smp','4','-nodefaults','-display','none','-serial','stdio','-no-reboot','-monitor','none','-qmp',f'unix:{qmp},server=on,wait=off','-drive','if=pflash,format=raw,unit=0,file=/usr/share/OVMF/OVMF_CODE_4M.fd,readonly=on','-drive',f'if=pflash,format=raw,unit=1,file={variables}','-kernel',str(source),'-initrd',str(w/'init.cpio.gz'),'-drive',f'if=none,id=payload,format=raw,file={w}/data.ext4,readonly=on','-device','virtio-blk-pci,drive=payload','-drive',f'if=none,id=handoff,format=raw,file={w}/target.ext4,readonly=on','-device','virtio-blk-pci,drive=handoff','-netdev',f'user,id=n0,restrict=on,hostfwd=tcp:127.0.0.1:{port}-:7373','-device','virtio-net-pci,netdev=n0,mac=52:54:00:12:34:56']
for device in ['0000:02:00.0','0000:02:00.1','0000:00:0d.0','0000:00:0d.2']:args+=['-device','vfio-pci,host='+device]
assert not a.busy_probe or a.receiver=='modelos'
args+=['-append','console=ttyS0 earlyprintk=serial,ttyS0,115200 keep_bootcon printk.time=1 kho=on efi=noruntime panic=-1 nokaslr reserve_mem=1M:2M:modelos-dps reserve_mem=2M:2M:modelos-free kho_scratch=512M,512M,0 modelos_keep_gpu_master receiver='+a.receiver+' tcp_policy='+a.policy+(' tcp_busy_probe=1'if a.busy_probe else '')]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
r=dict(linux_target_initramfs_sha256=sha(w/'target/linux.cpio.gz'),variant=a.variant,receiver=a.receiver,policy=a.policy,busy_probe=a.busy_probe,command=args,source_sha256=sha(source),target_sha256=sha(target),initrd_sha256=sha(w/'init.cpio.gz'),cubin_sha256=sha(b/('continuation/continuation.cubin'if a.variant=='original'else'queue-poll/leader.cubin')),before_vendor=vendor(),markers={})
log=out/'boot.log';zero=time.monotonic_ns();stop=threading.Event();result={}
def client_worker():result.update(client_run('127.0.0.1',port,out/'client.json',zero,stop))
def quit_vm():
 with socket.socket(socket.AF_UNIX)as s:
  s.settimeout(10);s.connect(str(qmp));f=s.makefile('rwb',buffering=0);json.loads(f.readline())
  text=log.read_text(errors='replace')
  found=re.search(r'timing_phys=(?:0x)?([0-9a-fA-F]+) timing_bytes=(\d+) timing_stride=(\d+) state_phys=(?:0x)?([0-9a-fA-F]+) state_bytes=(\d+)',text)
  commands=[{'execute':'qmp_capabilities'}]
  if found:
   r['timing_stride']=int(found[3])
   for name,phys,size in [('timing',int(found[1],16),int(found[2])),('requests',int(found[4],16),int(found[5]))]:
    commands.append({'execute':'pmemsave','arguments':{'val':phys,'size':size,'filename':str(out/(name+'.bin'))}})
  commands.append({'execute':'quit'})
  for command in commands:
   f.write((json.dumps(command)+'\n').encode())
   while True:
    reply=json.loads(f.readline())
    if 'return'in reply:break
    if 'error'in reply:raise RuntimeError(reply)
with log.open('w',buffering=1)as f:
 vm=subprocess.Popen(args,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT);thread=threading.Thread(target=client_worker,daemon=True);thread.start()
 try:
  while vm.poll()is None and (time.monotonic_ns()-zero)<420e9:
   text=log.read_text(errors='replace');now=time.monotonic_ns()-zero
   for marker in ['KEXEC_DPS_LOAD_BEGIN','KEXEC_DPS_LOAD_END','KEXEC_DPS_QUIESCE_BEGIN','KEXEC_EXEC_BEGIN','KEXEC_TCP_READY','KEXEC_TCP_LINUX_INIT']:
    if marker in text:r['markers'].setdefault(marker,now)
   if any(x in text for x in ['Kernel panic','KEXEC_DPS_SETUP_FAIL','KEXEC_CONT_SOURCE_TIMEOUT','KEXEC_CONT_SOURCE_MISMATCH']):break
   if not thread.is_alive()and (not result.get('pass')or 'KEXEC_TCP_COMPLETE id=6'in text):break
   time.sleep(.01)
  if vm.poll()is None:quit_vm()
  r['qemu_exit']=vm.wait(timeout=15)
 except BaseException as e:
  r['error']=repr(e)
  if vm.poll()is None:vm.kill()
  r['qemu_exit']=vm.wait(timeout=15)
 finally:stop.set();thread.join(timeout=5)
time.sleep(3);r['after_vendor']=vendor()
if r['after_vendor']=='0xffff':(b/'GPU_NEEDS_HOST_REBOOT').write_text('TCP handoff: vendor 0xffff; stop GPU work\n')
r['client_pass']=result.get('pass',False);(out/'result.json').write_text(json.dumps(r,indent=2)+'\n')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'state-cost'))
from analyze import analyze_run
try:r['checked']=analyze_run(out);r['pass']=True
except BaseException as e:r['pass']=False;r['validation_error']=repr(e)
(out/'result.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2),flush=True)
raise SystemExit(0 if r['pass']else 1)
