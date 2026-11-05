#!/usr/bin/env python3
"""Actual paired DPS execution; every GPU guest automatically holds shared flock."""
import argparse,hashlib,json,os,re,shutil,socket,subprocess,sys,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('policy',choices=['retain','reclaim','corrupt']);p.add_argument('--locked',action='store_true');p.add_argument('--output',required=True);a=p.parse_args();a.copy='tma'
if not a.locked:os.execvp('flock',['flock','/workspaces/gpu.lock',sys.executable,__file__,*sys.argv[1:],'--locked'])
base=Path('/workspaces/kexec');work=base/'buddy';run=Path(a.output);run.mkdir(parents=True,exist_ok=False)
def vendor():return Path('/sys/bus/pci/devices/0000:02:00.0/vendor').read_text().strip()
assert vendor()=='0x10de'and not(base/'GPU_NEEDS_HOST_REBOOT').exists()
devices=['0000:02:00.0','0000:02:00.1','0000:00:0d.0','0000:00:0d.2']
qmp=run/'qmp.sock';variables=run/'vars.fd';shutil.copyfile('/usr/share/OVMF/OVMF_VARS_4M.fd',variables)
source=base/'build-stock-buddy/arch/x86/boot/bzImage';target=work/'target/target'
cmd=['qemu-system-x86_64','-machine','q35,accel=kvm','-cpu','host,host-phys-bits=on','-global','q35-pcihost.pci-hole64-size=128G','-m','16384','-smp','4','-nodefaults','-display','none','-serial','stdio','-no-reboot','-net','none','-monitor','none','-qmp',f'unix:{qmp},server=on,wait=off','-drive','if=pflash,format=raw,unit=0,file=/usr/share/OVMF/OVMF_CODE_4M.fd,readonly=on','-drive',f'if=pflash,format=raw,unit=1,file={variables}','-kernel',str(source),'-initrd',str(work/'init.cpio.gz'),'-drive',f'if=none,id=payload,format=raw,file={work}/data.ext4,readonly=on','-device','virtio-blk-pci,drive=payload','-drive',f'if=none,id=handoff,format=raw,file={work}/target.ext4,readonly=on','-device','virtio-blk-pci,drive=handoff']
append='console=ttyS0 earlyprintk=serial,ttyS0,115200 keep_bootcon printk.time=1 kho=on efi=noruntime panic=-1 nokaslr reserve_mem=1M:2M:modelos-dps kho_scratch=512M,512M,0 modelos_keep_gpu_master dps_copy='+a.copy
append+=' reserve_mem=2M:2M:modelos-free'
if a.policy in ('reclaim','corrupt'):append+=' kexec_reclaim=1'
if a.policy=='corrupt':append+=' modelos_free_corrupt'
for d in devices:cmd+=['-device','vfio-pci,host='+d]
cmd+=['-append',append]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
r=dict(policy=a.policy,copy=a.copy,command=cmd,before_vendor=vendor(),source_sha256=sha(source),target_sha256=sha(target),initrd_sha256=sha(work/'init.cpio.gz'),cubin_sha256=sha(base/'dps/tma/resident.cubin'),markers={})
log=run/'boot.log';start=time.monotonic()
markers=['KEXEC_DPS_LOAD_BEGIN','KEXEC_DPS_LOAD_END','KEXEC_DPS_QUIESCE_BEGIN','KEXEC_EXEC_BEGIN','KEXEC_DPS_VALIDATED','KEXEC_DPS_REQUEST os=modelos case=0 repeat=0','KEXEC_DPS_PASS','MODELOS_READY']
def quit_vm():
 with socket.socket(socket.AF_UNIX)as s:
  s.settimeout(10);s.connect(str(qmp));f=s.makefile('rwb',buffering=0);json.loads(f.readline())
  commands=[{'execute':'qmp_capabilities'}]
  region=re.search(r'KEXEC_FREE_CAPTURE_DATA phys=(?:0x)?([0-9a-fA-F]+)',log.read_text(errors='replace'))
  if region:
   r['snapshot_file']=str(run/'snapshot.bin')
   commands.append({'execute':'pmemsave','arguments':{'val':int(region[1],16),'size':2<<20,'filename':r['snapshot_file']}})
  commands.append({'execute':'quit'})
  for command in commands:
   f.write((json.dumps(command)+'\n').encode())
   while True:
    reply=json.loads(f.readline())
    if 'return'in reply:break
    if 'error'in reply:
     if command['execute']=='pmemsave':r['snapshot_error']=reply['error'];break
     raise RuntimeError(reply['error'])
with log.open('w',buffering=1)as f:
 vm=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
 try:
  while vm.poll()is None and time.monotonic()-start<420:
   text=log.read_text(errors='replace');now=time.monotonic()-start
   for m in markers:
    if m in text:r['markers'].setdefault(m,now)
   if any(m in text for m in ['MODELOS_READY','Kernel panic','KEXEC_DPS_SETUP_FAIL','KEXEC_DPS_SOURCE_TIMEOUT','KEXEC_DPS_SOURCE_MISMATCH'])or re.search(r'REQUEST_CUDA .*status=[1-9]',text):break
   time.sleep(.1)
  if vm.poll()is None:quit_vm()
  r['qemu_exit']=vm.wait(timeout=15)
 except BaseException as e:
  r['error']=repr(e)
  if vm.poll()is None:vm.kill()
  r['qemu_exit']=vm.wait(timeout=15)
time.sleep(3);r['after_vendor']=vendor();r['wall_seconds']=time.monotonic()-start
if r['after_vendor']=='0xffff':(base/'GPU_NEEDS_HOST_REBOOT').write_text('DPS handoff: vendor 0xffff; stop GPU work\n')
text=log.read_text(errors='replace');root=Path(__file__).resolve().parents[3]
gold=json.loads((root/'docs/minimal-serve/reference.json').read_text())['cases']+json.loads((root/'docs/gpu-serve/l1-parallel-128-reference.json').read_text())['cases'][:1]
r['requests']={os_:[]for os_ in ['linux','modelos']}
for os_,case,repeat,count,elapsed,gpu,ids in re.findall(r'KEXEC_DPS_REQUEST os=(\w+) case=(\d+) repeat=(\d+) count=(\d+) elapsed_ns=(\d+) gpu_ns=(\d+) ids=([\d,]+)',text):
 row=dict(case=int(case),repeat=int(repeat),count=int(count),elapsed_ns=int(elapsed),gpu_ns=int(gpu),ids=list(map(int,ids.split(','))))
 row['equal']=row['ids']==gold[row['case']]['output_ids'];r['requests'][os_].append(row)
r['checks']={'complete_outputs':all(len(rows)==24 and sum(x['count']for x in rows)==1792 and all(x['equal']and x['count']==len(x['ids'])for x in rows)and {(x['case'],x['repeat'])for x in rows}=={(c,k)for k in range(4)for c in range(6)}for rows in r['requests'].values()),'source_probe':'KEXEC_DPS_SOURCE_PROBE status=1 command=25 ack=25'in text,'prejump_probe':'KEXEC_DPS_PREJUMP_PROBE status=1 command=26 ack=26'in text,'kernel_only':'MODELOS_PRIVILEGE cpl=0'in text and 'pid1_mm=none'in text and 'KEXEC_DPS_PASS'in text,'vendor_and_exit':r['after_vendor']=='0x10de'and r['qemu_exit']==0}
r['pass']=all(r['checks'].values())
returned=re.search(r'KEXEC_FREE_RECLAIM source_pages=(\d+) returned_pages=(\d+) returned_bytes=(\d+)',text)
admitted=re.search(r'KEXEC_ARENA_ADMITTED bytes=(\d+) blocks=(\d+)',text)
released=re.search(r'KEXEC_ARENA_RELEASE bytes=(\d+) bad_blocks=(\d+).*live_blocks=0',text)
r['returned_bytes']=int(returned[3])if returned else 0
r['arena_admitted']=bool(admitted and int(admitted[1])==8<<30 and int(admitted[2])==4096)
r['arena_released_intact']=bool(released and int(released[1])==8<<30 and int(released[2])==0)
r['snapshot_rejected']='KEXEC_FREE_REJECT reason=checksum'in text
r['arena_denied']='KEXEC_ARENA_DENIED'in text
if a.policy=='reclaim':r['pass']=r['pass']and r['returned_bytes']>8<<30 and r['arena_admitted']and r['arena_released_intact']
elif a.policy=='retain':r['pass']=r['pass']and r['returned_bytes']==0 and r['arena_denied']
else:r['pass']=r['pass']and r['returned_bytes']==0 and r['snapshot_rejected']and r['arena_denied']

end='KEXEC_DPS_REQUEST os=modelos case=0 repeat=0'
for key,begin in [('kexec_first_completed_request_seconds','KEXEC_EXEC_BEGIN'),('pause_first_completed_request_seconds','KEXEC_DPS_QUIESCE_BEGIN')]:
 if begin in r['markers']and end in r['markers']:r[key]=r['markers'][end]-r['markers'][begin]
r['timing']='warm request wall/GPU ns; handoff host polling 100ms, first whole 64-token request, not streaming TTFT'
(run/'result.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps({k:v for k,v in r.items()if k!='requests'},indent=2),flush=True)
raise SystemExit(0 if r['pass']else 1)
