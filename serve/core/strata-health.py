#!/usr/bin/env python3
"""Caller holds gpu.lock. One stock Linux guest runs existing ATen/cuBLAS code.

A guest engine exception is local to that guest. After VFIO teardown, real
PCI config plus this CUDA gate decide whether a shared recovery stop is needed.
"""
import json,os,resource,shlex,shutil,subprocess,time
from pathlib import Path

def run(guest,state):
 root=Path('/workspaces/modelos/baselines/stock-root');out=state/'health-runs'/time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())
 out.mkdir(parents=True);process=None;ok=False;error=None;command=[]
 python=Path('/workspaces/venvs/perf-sglang/bin/python')
 script=out/'health_check.py'
 script.write_text('''import torch
from pathlib import Path
torch.backends.cuda.matmul.allow_tf32=False
print("STRATA_STOCK_CUDA_BEGIN",flush=True)
a=torch.full((32,32),2.0,device="cuda",dtype=torch.float32)
b=torch.full((32,32),3.0,device="cuda",dtype=torch.float32)
c=a@b
torch.cuda.synchronize()
assert torch.equal(c.cpu(),torch.full((32,32),192.0,dtype=torch.float32))
print("STRATA_STOCK_CUDA_HEALTH_PASS fp32=1 matrix=32x32 existing_ATen_cuBLAS=1 no_TCP=1 no_LLM_tokens=1",flush=True)
Path(__file__).with_name("COMPLETE").write_text("pass\\n")
''')
 libs='/workspaces/venvs/perf-sglang/lib/python3.12/site-packages'
 env=['env',f'HOME={state}/home',f'TMPDIR={state}/tmp','PYTHONDONTWRITEBYTECODE=1',
      f'LD_LIBRARY_PATH={libs}/nvidia/cu13/lib:{libs}/torch/lib:/usr/lib',str(python),str(script)]
 (state/'job.sh').write_text('set -euo pipefail\nulimit -c 0\n'+shlex.join(env)+'\n')
 try:
  assert guest.vendor()=='0x10de' and not guest.STOP.exists(),'GPU stop before health guest'
  assert python.exists() and (state/'tools/boot/vmlinuz-6.12.113+deb13-amd64').exists()
  resource.setrlimit(resource.RLIMIT_CORE,(0,0))
  firmware=root/'usr/share/OVMF';shutil.copyfile(firmware/'OVMF_VARS_4M.fd',out/'vars.fd')
  disk=Path('/var/tmp/modelos-disk-tier/pack-iq3_s-ed59f920.raw');assert disk.exists()
  command=['qemu-system-x86_64','-machine','q35,accel=kvm','-cpu','host,host-phys-bits=on',
   '-global','q35-pcihost.pci-hole64-size=128G','-smp','4','-m','8192','-nodefaults','-display','none','-serial','stdio','-no-reboot','-monitor','none','-net','none',
   '-kernel',str(state/'tools/boot/vmlinuz-6.12.113+deb13-amd64'),'-initrd',str(state/'init.cpio.gz'),'-append','console=ttyS0 panic=-1 efi=noruntime',
   '-virtfs',f'local,path={root},mount_tag=perfroot,security_model=none,readonly=on',
   '-virtfs','local,path=/workspaces,mount_tag=workspace,security_model=none',
   '-drive',f'if=pflash,format=raw,unit=0,file={firmware}/OVMF_CODE_4M.fd,readonly=on',
   '-drive',f'if=pflash,format=raw,unit=1,file={out}/vars.fd',
   '-drive',f'if=none,id=weights,format=raw,cache=none,aio=threads,readonly=on,file={disk}','-device','virtio-blk-pci,drive=weights']
  for d in guest.DEVICES:command+=['-device','vfio-pci,host='+d]
  print('STRATA_STOCK_HEALTH',out,flush=True)
  with (out/'console.log').open('wb') as log:
   process=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
   result=process.wait(timeout=180)
  text=(out/'console.log').read_text(errors='replace')
  ok=result==0 and (out/'COMPLETE').exists() and 'STRATA_STOCK_CUDA_HEALTH_PASS ' in text and 'Xid (' not in text
 except Exception as exc:error=repr(exc)
 finally:
  if process is not None:guest.end_guest(process)
  try:vendor=guest.vendor()
  except Exception as exc:vendor='unreadable';error=repr(exc)
  ok=ok and vendor=='0x10de'
  record=dict(pass_=ok,error=error,vendor_after=vendor,command=command,boundary='stock Linux 6.12.113/NVIDIA 615.78.08; 8192 MiB, four vCPUs; FP32 ATen/cuBLAS 32x32 matmul, exact tensor gate; no TCP/LLM tokens')
  (out/'result.json').write_text(json.dumps(record,indent=2)+'\n')
  print('STRATA_STOCK_HEALTH_RESULT',int(ok),out,flush=True)
  if not ok:
   guest.STOP.parent.mkdir(parents=True,exist_ok=True)
   guest.STOP.write_text(f'Strata stock Linux CUDA health guest failed: {out}; vendor={vendor}; host recovery needed\n')
 return ok
