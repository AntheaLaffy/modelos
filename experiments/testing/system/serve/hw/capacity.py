#!/usr/bin/env python3
"""32-GiB stock-Linux capacity, core boot versus reclaiming minimal initramfs.

No host tuning, weight allocation, token generation or throughput measurement.
One queued lane job; each guest owns a separate short gpu.lock reservation.
"""
import argparse,fcntl,json,lzma,os,shutil,subprocess,sys,time
from pathlib import Path
HERE=Path(__file__).resolve().parent;BASE=Path('/workspaces/hw');STATE=Path('/workspaces/build/core-strata')
ROOT=Path('/workspaces/build/perf/root');ENGINE=STATE/'image/opt/strata/components/engine/0.1.45.3-linux-x86_64-cuda-cuda13'
DEVICES=['0000:02:00.0','0000:02:00.1','0000:00:0d.0','0000:00:0d.2'];STOP=Path('/workspaces/logs/gpu-serve/GPU_NEEDS_HOST_REBOOT')

def vendor():
 with Path('/sys/bus/pci/devices/0000:02:00.0/config').open('rb',buffering=0)as f:return int.from_bytes(f.read(2),'little')

def pack(root,out):
 with out.open('wb')as f:subprocess.run(['bash','-c','cd "$1";find . -print0 | cpio --null -o -H newc 2>/dev/null | gzip -n -1','bash',str(root)],stdout=f,check=True)

def prepare(job):
 includes=['-I/workspaces/src/nvidia-stock/'+x for x in ['src/common/sdk/nvidia/inc','kernel-open/common/inc','src/nvidia/arch/nvalloc/unix/include']]
 subprocess.run(['cc','-O2','-shared','-fPIC',str(HERE/'capacity-probe.c'),*includes,'-ldl','-o',str(job/'probe.so')],check=True)
 for mode in json.loads((job/'modes.json').read_text())if(job/'modes.json').exists()else['core','lean']:
  run=job/mode;run.mkdir();root=run/'init-root'
  if mode=='core':
   shutil.copytree(STATE/'init',root,symlinks=True,copy_function=os.link)
   text=(root/'init').read_text().replace('/workspaces/build/core-strata/job.sh',str(run/'job.sh'))
  else:
   shutil.copytree(STATE/'init',root,symlinks=True,copy_function=os.link,ignore=shutil.ignore_patterns('nvidia.ko','nvidia-uvm.ko','drm.ko','smoke.cubin','reference','ext4.ko','crc16.ko','crc32c-intel.ko','crc32c_generic.ko','jbd2.ko','mbcache.ko','virtio_blk.ko','failover.ko','net_failover.ko','virtio_net.ko'))
   text=(STATE/'init/init').read_text()
   # Keep the stock kernel and exact modules. Load their bytes from the 9p
   # workspace instead of retaining another ramfs copy after module insertion.
   for line in text.splitlines():
    if line.startswith('insmod /')and not line.startswith(('insmod /9p','insmod /netfs')):
     text=text.replace(line,line.replace('insmod /','insmod /workspaces/build/core-strata/init/'))
   text=text.replace('ip link set lo up','ip link set lo up')
   # External module paths are reached through /sysroot before switching root.
   text=text.replace('insmod /workspaces/','insmod /sysroot/workspaces/')
   text=text[:text.index('chroot /sysroot')]+f'exec /bin/busybox switch_root /sysroot /bin/bash {run}/job.sh\n'
  (root/'init').unlink();(root/'init').write_text(text);(root/'init').chmod(0o755)
  # The core column keeps the original frontend imports. Lean uses the exact
  # same C++ engine directly; a frontend may reside outside the memory budget.
  cfg=json.loads(Path('/workspaces/models/strata-resident/iq3_s/model-config.json').read_text())
  args=[str(ENGINE/'strata'),'--pack','/model/'+cfg['paths']['pack'],'--native','/model/'+cfg['paths']['native'],'--expert-profile',str(STATE/'source/data/expert-profile.bin'),'--expert-cache','auto','--prefill','512','--spec','6','--spec-min-p','.7','--mtp','/model/'+cfg['paths']['mtp'],'--max-context','8192','--kv','int8','--batch','4','--batch-max-context','8192','--batch-mtp','--no-low-ram','--resident-experts','--serve']
  if 'ple'in cfg['paths']:args+=['--ple-gguf','/model/'+cfg['paths']['ple']]
  (run/'model.json').write_text(json.dumps(dict(precision=cfg['precision'],boundary='before first model CUDA allocation; no weights allocated, no requests; UD-Q3_K_XL image was removed')))
  (run/'args.json').write_text(json.dumps(args))
  import shlex
  env=f'export LD_LIBRARY_PATH={ENGINE}:/usr/lib\nexport HW_CAPACITY_RUN={run}\nexport STRATA_RESIDENT_HEADROOM_GIB=0.5 STRATA_OFFLINE=1\n'
  script='set -eu\n'+env+f'cat /proc/meminfo > {run}/boot-meminfo\ncat /proc/modules > {run}/boot-modules\nnvidia-smi -q -x > {run}/driver-only.xml\n'
  if mode=='core':
   script+=f'''{STATE}/image/opt/strata/terminal/python/bin/python3 - <<'CAP'
import sys,os,json,subprocess
sys.path[:0]=[{str(STATE/'source')!r},{str(STATE/'source/tools')!r}]
import setup,strata_tokenizer
from serve.server import StrataEngine,Service,ChatTemplate,MockEngine,serve
args=json.load(open({str(run/'args.json')!r}))
env=dict(os.environ,LD_PRELOAD={str(job/'probe.so')!r})
subprocess.run(args,env=env,check=True)
CAP
'''
  else:script+='export LD_PRELOAD='+str(job/'probe.so')+'\nexec '+shlex.join(args)+'\n'
  (run/'job.sh').write_text(script);pack(root,run/'init.cpio.gz')

def guest(job,mode):
 run=job/mode;result=dict(mode=mode,pass_=False,start=time.time());vm=None
 try:
  assert vendor()==0x10de and not STOP.exists(),'GPU stop condition'
  firmware=ROOT/'usr/share/OVMF';shutil.copyfile(firmware/'OVMF_VARS_4M.fd',run/'vars.fd')
  cmd=['qemu-system-x86_64','-machine','q35,accel=kvm','-cpu','host,host-phys-bits=on','-global','q35-pcihost.pci-hole64-size=128G','-smp','24,sockets=1,cores=24,threads=1','-m','32768','-nodefaults','-display','none','-serial','stdio','-no-reboot','-monitor','none','-net','none','-kernel',str(STATE/'tools/boot/vmlinuz-6.12.113+deb13-amd64'),'-initrd',str(run/'init.cpio.gz'),'-append','console=ttyS0 panic=-1 efi=noruntime','-virtfs',f'local,path={ROOT},mount_tag=perfroot,security_model=none,readonly=on','-virtfs','local,path=/workspaces,mount_tag=workspace,security_model=none','-drive',f'if=pflash,format=raw,unit=0,file={firmware}/OVMF_CODE_4M.fd,readonly=on','-drive',f'if=pflash,format=raw,unit=1,file={run}/vars.fd','-drive','if=none,id=weights,format=raw,cache=none,aio=threads,readonly=on,file=/var/tmp/modelos-disk-tier/pack-iq3_s-ed59f920.raw','-device','virtio-blk-pci,drive=weights']
  for device in DEVICES:cmd+=['-device','vfio-pci,host='+device]
  (run/'qemu.json').write_text(json.dumps(cmd))
  with(run/'boot.log').open('wb')as log:
   vm=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
   vm.wait(timeout=75)
  result['pass_']=vm.returncode==0 and(run/'complete.json').exists()
  if not result['pass_']:result['error']='No allocation-boundary marker; see boot.log'
 except BaseException as e:result['error']=repr(e)
 finally:
  if vm and vm.poll()is None:vm.terminate();vm.wait(timeout=15)
  result['vendor']=hex(vendor())
  if result['vendor']=='0xffff':STOP.write_text('Capacity audit vendor 0xffff; stop\n')
  result['end']=time.time();(run/'done.json').write_text(json.dumps(result,indent=2)+'\n')
 return result

def run(job):
 result=dict(start=time.time(),rows=[])
 try:
  for mode in json.loads((job/'modes.json').read_text())if(job/'modes.json').exists()else['core','lean']:
   subprocess.run(['flock','/workspaces/gpu.lock',sys.executable,str(HERE/'capacity.py'),'guest',str(job),'--mode',mode],check=True)
   row=json.loads((job/mode/'done.json').read_text());result['rows'].append(row)
   if row.get('vendor')=='0xffff':break
 except BaseException as e:result['error']=repr(e)
 finally:result['end']=time.time();(job/'done.json').write_text(json.dumps(result,indent=2)+'\n')

def submit(job,modes=None):
 assert job.resolve().is_relative_to(BASE);job.mkdir(parents=True,exist_ok=False)
 with(BASE/'queue.lock').open('a')as guard:
  fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
  if modes:(job/'modes.json').write_text(json.dumps(modes))
  source=job/'source';source.mkdir()
  for name in ['capacity.py','capacity-probe.c']:shutil.copyfile(HERE/name,source/name)
  prepare(job)
  with(job/'job.log').open('wb')as log:
   child=subprocess.Popen([sys.executable,str(source/'capacity.py'),'run',str(job)],stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True,pass_fds=(guard.fileno(),))
  (job/'queued.json').write_text(json.dumps(dict(pid=child.pid,marker=str(job/'done.json'))));print(job/'done.json')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['submit','run','guest']);p.add_argument('job',type=Path);p.add_argument('--mode',choices=['core','lean']);p.add_argument('--modes',nargs='+',choices=['core','lean']);a=p.parse_args()
 if a.action=='submit':submit(a.job,a.modes)
 elif a.action=='run':run(a.job)
 else:guest(a.job,a.mode)
