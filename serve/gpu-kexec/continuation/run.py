#!/usr/bin/env python3
"""Actual paired DPS execution; every GPU guest automatically holds shared flock."""
import argparse,hashlib,json,os,re,shutil,socket,subprocess,sys,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--split',type=int,choices=[8,32],required=True);p.add_argument('--corrupt-cursor',action='store_true');p.add_argument('--locked',action='store_true');p.add_argument('--output',required=True);a=p.parse_args();a.copy='tma'
if not a.locked:os.execvp('flock',['flock','/workspaces/gpu.lock',sys.executable,__file__,*sys.argv[1:],'--locked'])
base=Path('/workspaces/kexec');work=base/'continuation';run=Path(a.output);run.mkdir(parents=True,exist_ok=False)
def vendor():return Path('/sys/bus/pci/devices/0000:02:00.0/vendor').read_text().strip()
assert vendor()=='0x10de'and not(base/'GPU_NEEDS_HOST_REBOOT').exists()
devices=['0000:02:00.0','0000:02:00.1','0000:00:0d.0','0000:00:0d.2']
qmp=run/'qmp.sock';variables=run/'vars.fd';shutil.copyfile('/usr/share/OVMF/OVMF_VARS_4M.fd',variables)
source=base/'build-stock-buddy/arch/x86/boot/bzImage';target=work/'target/target'
cmd=['qemu-system-x86_64','-machine','q35,accel=kvm','-cpu','host,host-phys-bits=on','-global','q35-pcihost.pci-hole64-size=128G','-m','16384','-smp','4','-nodefaults','-display','none','-serial','stdio','-no-reboot','-net','none','-monitor','none','-qmp',f'unix:{qmp},server=on,wait=off','-drive','if=pflash,format=raw,unit=0,file=/usr/share/OVMF/OVMF_CODE_4M.fd,readonly=on','-drive',f'if=pflash,format=raw,unit=1,file={variables}','-kernel',str(source),'-initrd',str(work/'init.cpio.gz'),'-drive',f'if=none,id=payload,format=raw,file={work}/data.ext4,readonly=on','-device','virtio-blk-pci,drive=payload','-drive',f'if=none,id=handoff,format=raw,file={work}/target.ext4,readonly=on','-device','virtio-blk-pci,drive=handoff']
append='console=ttyS0 earlyprintk=serial,ttyS0,115200 keep_bootcon printk.time=1 kho=on efi=noruntime panic=-1 nokaslr reserve_mem=1M:2M:modelos-dps kho_scratch=512M,512M,0 modelos_keep_gpu_master dps_copy='+a.copy
append+=' reserve_mem=2M:2M:modelos-free request_split='+str(a.split)
if a.corrupt_cursor:append+=' request_corrupt=1'
for d in devices:cmd+=['-device','vfio-pci,host='+d]
cmd+=['-append',append]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
r=dict(split=a.split,corrupt_cursor=a.corrupt_cursor,copy=a.copy,command=cmd,before_vendor=vendor(),source_sha256=sha(source),target_sha256=sha(target),initrd_sha256=sha(work/'init.cpio.gz'),cubin_sha256=sha(work/'continuation.cubin'),markers={})
log=run/'boot.log';start=time.monotonic()
markers=['KEXEC_DPS_LOAD_BEGIN','KEXEC_DPS_LOAD_END','KEXEC_DPS_QUIESCE_BEGIN','KEXEC_EXEC_BEGIN','KEXEC_CONT_VALIDATED','KEXEC_CONT_CHUNK os=modelos stage=next case=0','KEXEC_CONT_PASS','MODELOS_READY']
def quit_vm():
 with socket.socket(socket.AF_UNIX)as s:
  s.settimeout(10);s.connect(str(qmp));f=s.makefile('rwb',buffering=0);json.loads(f.readline())
  commands=[{'execute':'qmp_capabilities'}]
  commands.append({'execute':'quit'})
  for command in commands:
   f.write((json.dumps(command)+'\n').encode())
   while True:
    reply=json.loads(f.readline())
    if 'return'in reply:break
    if 'error'in reply:
     raise RuntimeError(reply['error'])
with log.open('w',buffering=1)as f:
 vm=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
 try:
  while vm.poll()is None and time.monotonic()-start<420:
   text=log.read_text(errors='replace');now=time.monotonic()-start
   for m in markers:
    if m in text:r['markers'].setdefault(m,now)
   if any(m in text for m in ['MODELOS_READY','Kernel panic','KEXEC_DPS_SETUP_FAIL','KEXEC_CONT_SOURCE_TIMEOUT','KEXEC_CONT_SOURCE_MISMATCH'])or re.search(r'REQUEST_CUDA .*status=[1-9]',text):break
   time.sleep(.1)
  if vm.poll()is None:quit_vm()
  r['qemu_exit']=vm.wait(timeout=15)
 except BaseException as e:
  r['error']=repr(e)
  if vm.poll()is None:vm.kill()
  r['qemu_exit']=vm.wait(timeout=15)
time.sleep(3);r['after_vendor']=vendor();r['wall_seconds']=time.monotonic()-start
if r['after_vendor']=='0xffff':(base/'GPU_NEEDS_HOST_REBOOT').write_text('DPS handoff: vendor 0xffff; stop GPU work\n')
(run/'result.json').write_text(json.dumps(r,indent=2)+'\n')
from analyze import analyze_run
try:
 evidence=analyze_run(run);r['pass']=True;r['source_comparisons']=evidence['source_comparisons'];r['target_comparisons']=evidence['target_comparisons'];r['resumed_comparisons']=evidence['resumed_comparisons']
except Exception as e:r['pass']=False;r['validation_error']=repr(e)
(run/'result.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2),flush=True)
raise SystemExit(0 if r['pass']else 1)
