#!/usr/bin/env python3
"""Bounded guest experiment; invoke with flock /workspaces/gpu.lock."""
import hashlib,json,os,re,shutil,socket,subprocess,sys,time
from pathlib import Path
base=Path('/workspaces/kexec');mode=sys.argv[1];assert mode in ('cold','k1','k2')
output=Path(os.environ.get('KEXEC_RUN_DIR',str(base)));output.mkdir(parents=True,exist_ok=True)
receiver=os.environ.get('KEXEC_RECEIVER','modelos');assert receiver in ('modelos','linux')
request=os.environ.get('KEXEC_REQUEST','');action='';emitted=0
if request:
 action,count=request.split(':');emitted=int(count)
 assert mode=='k1' and action in ('restore','replay') and emitted in (8,32)
assert receiver!='linux' or (request and mode=='k1' and action=='restore')
corrupt=os.environ.get('KEXEC_CORRUPT_REQUEST','0')=='1'
assert not corrupt or request
run=output/(mode+'-'+time.strftime('%Y%m%dT%H%M%SZ',time.gmtime()));run.mkdir()
devices=['0000:02:00.0','0000:02:00.1','0000:00:0d.0','0000:00:0d.2']
def snapshot():
 return {n:dict(vendor=(Path('/sys/bus/pci/devices')/n/'vendor').read_text().strip(),driver=(Path('/sys/bus/pci/devices')/n/'driver').resolve().name)for n in devices}
def quit_vm(path,capture=None):
 with socket.socket(socket.AF_UNIX)as s:
  s.settimeout(10);s.connect(str(path));f=s.makefile('rwb',buffering=0);json.loads(f.readline())
  commands=[{'execute':'qmp_capabilities'}]
  if capture:commands.append({'execute':'pmemsave','arguments':capture})
  commands.append({'execute':'quit'})
  for command in commands:
   f.write((json.dumps(command)+'\n').encode())
   while True:
    reply=json.loads(f.readline())
    if 'return'in reply:break
    if 'error'in reply:
     if command['execute']=='pmemsave':r['request_dump_error']=reply['error'];break
     raise RuntimeError(reply['error'])
before=snapshot();assert before[devices[0]]['vendor']=='0x10de';assert all(v['driver']=='vfio-pci' for v in before.values())
assert not (base/'GPU_NEEDS_HOST_REBOOT').exists()
qmp=run/'qmp.sock';variables=run/'vars.fd';shutil.copyfile('/usr/share/OVMF/OVMF_VARS_4M.fd',variables)
target=Path(os.environ.get('KEXEC_TARGET_IMAGE',str(base/'build-gpu/arch/x86/boot/bzImage')))
disk=Path(os.environ.get('KEXEC_PAYLOAD_DISK',str(base/'payload.ext4')))
kernel=target if mode=='cold' else base/'build-stock/arch/x86/boot/bzImage'
cmd=['qemu-system-x86_64','-machine','q35,accel=kvm','-cpu','host,host-phys-bits=on','-global','q35-pcihost.pci-hole64-size=128G','-m','16384','-smp','4','-nodefaults','-display','none','-serial','stdio','-no-reboot','-net','none','-monitor','none','-qmp',f'unix:{qmp},server=on,wait=off','-drive','if=pflash,format=raw,unit=0,file=/usr/share/OVMF/OVMF_CODE_4M.fd,readonly=on','-drive',f'if=pflash,format=raw,unit=1,file={variables}','-kernel',str(kernel)]
append='console=ttyS0 earlyprintk=serial,ttyS0,115200 keep_bootcon printk.time=1 kho=on efi=noruntime panic=-1 nokaslr'
if mode=='cold':
 physical=0x400000000
 meta=json.loads((base/'payload-files.json').read_text())
 manifest=run/'cold-manifest.bin'
 import struct
 manifest.write_bytes(struct.pack('<8sQQQIIIIIIQ',b'Q3KHO001',meta['weights_bytes'],meta['cubin_offset'],meta['cubin_bytes'],meta['weights_fnv'],meta['cubin_fnv'],0,0,0,0,0))
 cmd+=['-device',f'loader,file={base}/disk-files/weights.bin,addr={physical},force-raw=on',
       '-device',f'loader,file={base}/disk-files/qwen.cubin,addr={physical+meta["cubin_offset"]},force-raw=on',
       '-device',f'loader,file={manifest},addr={physical+(1280<<20)-4096},force-raw=on',
       '-drive',f'if=none,id=payload,format=raw,file={disk},readonly=on','-device','virtio-blk-pci,drive=payload']
 append+=' reserve_mem=1280M:4G:modelos-image'

else:
 cmd+=['-initrd',os.environ.get('KEXEC_INITRD',str(base/'warm-init.cpio.gz')),'-drive',f'if=none,id=payload,format=raw,file={disk},readonly=on','-device','virtio-blk-pci,drive=payload']
 append+=' kho_scratch=256M reserve_mem=1280M:2M:modelos-image firmware_class.path=/payload'
 if mode=='k2':append+=' kexec_keep_gpu=1'
 if request:append+=' reserve_mem=64M:2M:modelos-request kexec_request='+request
 if corrupt:append+=' kexec_request_corrupt=1'
if receiver=='linux':append+=' kexec_target=linux'
if 'KEXEC_HANDOFF_DISK'in os.environ:
 cmd+=['-drive',f'if=none,id=handoff,format=raw,file={os.environ["KEXEC_HANDOFF_DISK"]},readonly=on','-device','virtio-blk-pci,drive=handoff']
cmd+=['-append',append]
for d in devices:cmd+=['-device','vfio-pci,host='+d]
r=dict(mode=mode,receiver=receiver,before=before,command=cmd,image_sha256=hashlib.sha256(kernel.read_bytes()).hexdigest(),markers={},target_image_sha256=hashlib.sha256((target if 'KEXEC_TARGET_IMAGE'in os.environ or mode=='cold' else base/'disk-files/target').read_bytes()).hexdigest())
start=time.monotonic();log=run/'boot.log'
with log.open('w',buffering=1)as f:
 p=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
 try:
  while p.poll()is None and time.monotonic()-start<420:
   text=log.read_text(errors='replace');now=time.monotonic()-start
   for marker in ('KEXEC_REQUEST_QUIESCE_BEGIN','KEXEC_REQUEST_CHECKPOINT_READY','KEXEC_REQUEST_PUBLISHED','KEXEC_REQUEST_VALIDATED','KEXEC_REQUEST_PASS','KEXEC_REFERENCE_CONTEXT_HELD','KEXEC_PAYLOAD_READY','KEXEC_EXEC_BEGIN','KEXEC_NVIDIA_SHUTDOWN','KEXEC_PAYLOAD_PASS','MODELOS_NVIDIA: RM/PCI ready','L1_QWEN_WEIGHTS_READY','L1_QWEN_PERSISTENT_SUBMIT','KEXEC_FIRST_TOKEN','MODELOS_READY'):
    if marker in text:r['markers'].setdefault(marker,now)
   if 'MODELOS_READY' in text or 'KEXEC_LINUX_READY'in text or 'Kernel panic' in text or any(x in text for x in ('KEXEC_PRODUCER_COMPUTE_FAIL','KEXEC_PRODUCER_PAYLOAD_FAIL','KEXEC_LOAD_FAIL','KEXEC_OLD_STATE_MISSING')):break
   time.sleep(.1)
  if p.poll()is None:
   capture=None
   if request and not corrupt and receiver=='modelos':
    saved=Path(os.environ.get('KEXEC_REQUEST_DIR',str(base/'request-state')))/('checkpoint-'+str(emitted)+'.bin')
    region=re.search(r'KEXEC_REQUEST_VALIDATED kho_boot=1 phys=(0x[0-9a-fA-F]+) arena=(\d+)',text)
    if region and not saved.exists():
     assert int(region[2])+4096<=64<<20
     capture={'val':int(region[1],16),'size':int(region[2])+4096,'filename':str(saved)}
     r['request_dump']=str(saved)
   quit_vm(qmp,capture)
  r['qemu_exit']=p.wait(timeout=15)
 except BaseException as e:
  r['error']=repr(e)
  if p.poll()is None:p.kill()
  r['qemu_exit']=p.wait(timeout=15)
r['wall_seconds']=time.monotonic()-start;time.sleep(3);r['after']=snapshot()
r['needs_host_reboot']=r['after'][devices[0]]['vendor']=='0xffff'
if r['needs_host_reboot']:(base/'GPU_NEEDS_HOST_REBOOT').write_text('Stop GPU work: vendor 0xffff\n')
text=log.read_text(errors='replace');m=re.search(r'KEXEC_FIRST_TOKEN token=(\d+) expected=(\d+)',text)
ref=json.loads(Path('/workspaces/repository/docs/minimal-serve/reference.json').read_text())['cases'][0]['output_ids'][emitted]
r['reference_token']=ref;r['actual_token']=int(m[1])if m else None
r['token_pass']=bool(m and int(m[1])==ref and int(m[2])==ref)
r['payload_pass']='KEXEC_PAYLOAD_PASS'in text if receiver=='modelos' else 'KEXEC_LINUX_VALIDATED kho_boot=1'in text
a=re.search(r'KEXEC_ADOPT_CONTROL .*status=0x([0-9a-fA-F]+)',text)
r['adoption_status']=int(a[1],16) if a else None
r['adoption_pass']=bool(a and int(a[1],16)==0)
r['producer_flr_observed']='KEXEC_GPU_FLR_CALLED' in text
r['pass']=r['token_pass'] and (mode=='cold'or r['payload_pass']) and r['qemu_exit']==0
if 'KEXEC_FIRST_TOKEN'in r['markers']:
 r['first_token_seconds']=r['markers']['KEXEC_FIRST_TOKEN']-r['markers'].get('KEXEC_EXEC_BEGIN',0)
if 'KEXEC_EXEC_BEGIN' in r['markers']:
 for label,marker in [('rm_registration_seconds','MODELOS_NVIDIA: RM/PCI ready'),('weights_ready_seconds','L1_QWEN_WEIGHTS_READY'),('cubin_submit_seconds','L1_QWEN_PERSISTENT_SUBMIT')]:
  if marker in r['markers']:r[label]=r['markers'][marker]-r['markers']['KEXEC_EXEC_BEGIN']
if request:
 golden=json.loads(Path('/workspaces/repository/docs/minimal-serve/reference.json').read_text())['cases'][0]
 position=len(golden['input_ids'])+emitted-1
 observed=[tuple(map(int,m))for m in re.findall(r'KEXEC_REQUEST_TOKEN index=(\d+) token=(\d+) expected=(\d+)',text)]
 expected=[(i,golden['output_ids'][i],golden['output_ids'][i])for i in range(emitted,emitted+8)]
 status=re.search(r'KEXEC_REQUEST_PASS mode=(\w+) emitted=(\d+) position=(\d+) tokens=(\d+) gpu_steps=(\d+)',text)
 steps=8+(position if action=='replay' else 0)
 r['request_action']=action;r['request_emitted']=emitted;r['request_observed']=observed
 r['request_pass']=observed==expected and bool(status and status[1]==action and tuple(map(int,status.groups()[1:]))==(emitted,position,8,steps))
 r['request_rejected']=bool(re.search(r'KEXEC_REQUEST_REJECT reason=state-fnv',text))
 released=('release=1 matched=8'in text and 'L1_RM_FREE status=0x00000000'in text)if receiver=='modelos'else 'KEXEC_LINUX_RELEASE status=0 drained=1 context_released=1'in text
 r['pass']=r['pass'] and r['request_pass'] and 'KEXEC_REQUEST_PRODUCER_PASS context_released=1'in text and released
 if 'KEXEC_FIRST_TOKEN'in r['markers'] and 'KEXEC_REQUEST_QUIESCE_BEGIN'in r['markers']:
  r['request_pause_seconds']=r['markers']['KEXEC_FIRST_TOKEN']-r['markers']['KEXEC_REQUEST_QUIESCE_BEGIN']
r['timing']='host monotonic marker polling, 100ms resolution; cold from QEMU spawn, warm from pre-kexec marker'
(run/'result.json').write_text(json.dumps(r,indent=2)+'\n')
(output/(mode+'-latest.json')).write_text(json.dumps(dict(run=str(run),**r),indent=2)+'\n')
print(json.dumps(dict(run=str(run),**r),indent=2),flush=True)
raise SystemExit(0 if r['pass']else 1)
