#!/usr/bin/env python3
"""One lane-owned stock guest. Caller holds /workspaces/gpu.lock."""
import argparse,json,os,shutil,subprocess,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('name');p.add_argument('job',type=Path);a=p.parse_args()
base=Path('/workspaces/gpu');run=base/'runs'/a.name;run.mkdir(parents=True,exist_ok=False)
assets=Path('/workspaces/serve/toolchain')
kernel=assets/'boot/vmlinuz-6.12.113+deb13-amd64'
if not kernel.exists():kernel=Path('/boot/vmlinuz-6.12.113+deb13-amd64')
firmware=assets/'usr/share/OVMF'
if not(firmware/'OVMF_CODE_4M.fd').exists():firmware=Path('/usr/share/OVMF')
devs=('0000:02:00.0','0000:02:00.1','0000:00:0d.0','0000:00:0d.2')
def devices():
 return {d:('0x%04x'%int.from_bytes((Path('/sys/bus/pci/devices')/d/'config').open('rb').read(2),'little'),(Path('/sys/bus/pci/devices')/d/'driver').resolve().name)for d in devs}
before=devices();assert before[devs[0]][0]=='0x10de'and all(v[1]=='vfio-pci'for v in before.values())
assert not Path('/workspaces/logs/gpu-serve/GPU_NEEDS_HOST_REBOOT').exists()
boot=Path('/workspaces/engine/boot')
if not (boot/'init').exists():
 boot.mkdir(parents=True,exist_ok=True)
 subprocess.run(['bash','-c','gzip -dc /workspaces/build/perf/init.cpio.gz | cpio -id --quiet --no-absolute-filenames'],cwd=boot,check=True)
root=run/'boot';shutil.copytree(boot,root,copy_function=os.link,symlinks=True)
init=(root/'init').read_text();assert init.count('/workspaces/build/perf/job.sh')==1
(root/'init').unlink();(root/'init').write_text(init.replace('/workspaces/build/perf/job.sh',str(run/'job.sh')));(root/'init').chmod(0o755)
shutil.copyfile(a.job,run/'job.sh')
subprocess.run(['bash','-c','find . -print0 | cpio --null -o -H newc 2>/dev/null | gzip -n -1 > ../init.cpio.gz'],cwd=root,check=True)
local=base/'local';local.mkdir(exist_ok=True);shutil.copyfile(firmware/'OVMF_VARS_4M.fd',run/'vars.fd')
cmd=['qemu-system-x86_64','-machine','q35,accel=kvm','-cpu','host,host-phys-bits=on','-global','q35-pcihost.pci-hole64-size=128G','-smp','4','-m','24576','-nodefaults','-display','none','-serial','stdio','-no-reboot','-monitor','none','-net','none','-kernel',str(kernel),'-initrd',str(run/'init.cpio.gz'),'-append','console=ttyS0 panic=-1 efi=noruntime','-virtfs','local,path=/workspaces/build/perf/root,mount_tag=perfroot,security_model=none,readonly=on','-virtfs','local,path=/workspaces,mount_tag=workspace,security_model=none','-virtfs',f'local,path={local},mount_tag=perflocal,security_model=none','-drive',f'if=pflash,format=raw,unit=0,file={firmware}/OVMF_CODE_4M.fd,readonly=on','-drive',f'if=pflash,format=raw,unit=1,file={run}/vars.fd']
for d in devs:cmd+=['-device','vfio-pci,host='+d]
start=time.monotonic();status=-1
try:
 with (run/'console.log').open('wb')as f:
  proc=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT)
  try:status=proc.wait(timeout=480)
  except BaseException:proc.kill();proc.wait();raise
finally:
 after=devices();bad=after[devs[0]][0]=='0xffff'
 if bad:
  (base/'GPU_STOP').write_text('0xffff; stop GPU work\n')
  Path('/workspaces/logs/gpu-serve/GPU_NEEDS_HOST_REBOOT').write_text('0xffff after GPU lane guest '+str(run)+'; stop GPU work\n')
 text=(run/'console.log').read_text(errors='replace');passed='PERF_JOB_EXIT=0'in text and after==before and not bad and status==0
 (run/'guest.json').write_text(json.dumps(dict(pass_=passed,before=before,after=after,seconds=time.monotonic()-start,command=cmd),indent=2)+'\n')
print('GPU_GUEST',a.name,'pass',passed,'gpu_stop',bad,flush=True)
raise SystemExit(0 if passed else 1)
