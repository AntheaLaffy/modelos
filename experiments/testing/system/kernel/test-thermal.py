#!/usr/bin/env python3
"""Test real thermal trips/governor with fake devices in a bounded CPU VM."""
import argparse,hashlib,json,os,re,shutil,signal,socket,subprocess
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--profile',default='modelos-trim-thermal-probe');p.add_argument('--log-dir',required=True);a=p.parse_args()
def stop(signum,frame):raise SystemExit(128+signum)
signal.signal(signal.SIGTERM,stop)
repo=Path(__file__).resolve().parent.parent;src=Path(os.environ.get('LINUX_SRC','/workspaces/src/linux'));build=Path(os.environ.get('BUILD_ROOT','/workspaces/build'));base=build/'modelos-trim-cpu';out=build/a.profile;log=Path(a.log_dir)
assert out.parent==build and out!=base and not out.exists(),out
log.mkdir(parents=True,exist_ok=True);cfg=(base/'.config').read_text();assert 'CONFIG_MODELOS_KERNEL_ONLY=y' in cfg and 'CONFIG_THERMAL=y' in cfg
assert not any('CONFIG_'+o+'=y' in cfg for o in ['SYSFS','THERMAL_NETLINK','THERMAL_STATISTICS','THERMAL_DEBUGFS'])
makefile=src/'init/Makefile';target=src/'init/modelos_thermal_probe.c';assert not target.exists()
subprocess.run(['git','-C',str(src),'diff','--exit-code','--','init/Makefile'],check=True)
original=makefile.read_bytes();overlay=original+b'\nobj-$(CONFIG_MODELOS) += modelos_thermal_probe.o\n';fixture=(repo/'kernel/thermal-probe.c').read_bytes();digest=lambda f:hashlib.sha256(f.read_bytes()).hexdigest();protected={str(f.relative_to(base)):digest(f) for f in [base/'vmlinux',base/'arch/x86/boot/bzImage',base/'.config']}
shutil.copytree(base,out,symlinks=True)
env={**os.environ,'PATH':'/usr/bin:'+os.environ['PATH'],'BOOT_TIMEOUT':'30','BUILD_ROOT':str(build)}
receipt={'classification':'temporary CPU functional probe, no GPU/network/disk/initrd','profile':a.profile,'cpus':4,'ram_MiB':1024,'source_commit':subprocess.check_output(['git','-C',str(src),'rev-parse','HEAD'],text=True).strip(),'source_diff_sha256':hashlib.sha256(subprocess.check_output(['git','-C',str(src),'diff'])).hexdigest(),'fixture_sha256':hashlib.sha256(fixture).hexdigest(),'config_sha256':digest(base/'.config'),'pass':False}
try:
 target.write_bytes(fixture);makefile.write_bytes(overlay)
 with (log/'build.log').open('w') as f:subprocess.run(['make','-C',str(src),'O='+str(out),'LLVM=1','-j4','bzImage','vmlinux'],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
 receipt.update({'vmlinux_sha256':digest(out/'vmlinux'),'bzImage_sha256':digest(out/'arch/x86/boot/bzImage')})
 with (log/'boot.log').open('w') as f:subprocess.run(['bash',str(repo/'kernel/boot.sh'),a.profile],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
 text=(log/'boot.log').read_text();cpus=sorted(set(map(int,re.findall(r'MODELOS_BUSY cpu=(\d+) elapsed_s=20.*cpl=0 mm=none',text))));marker=next((l for l in text.splitlines() if 'MODELOS_THERMAL_PROBE PASS' in l),None)
 assert marker and cpus==[0,1,2,3] and 'MODELOS_THERMAL_PROBE FAIL' not in text and 'VM_QMP_QUIT' in text
 receipt.update({'pass':True,'result':marker,'busy_cpus_20s':cpus})
finally:
 try:
  # Quit only this probe's socket if an interrupted wrapper left a VM alive.
  qmp=out/'qmp.sock'
  if qmp.exists():
   with socket.socket(socket.AF_UNIX) as c:
    c.settimeout(5);c.connect(str(qmp));f=c.makefile('rwb',buffering=0);json.loads(f.readline())
    for cmd in ['qmp_capabilities','quit']:
     f.write((json.dumps({'execute':cmd})+'\n').encode())
     while 'return' not in json.loads(f.readline()):pass
 finally:
  assert makefile.read_bytes()==overlay and target.read_bytes()==fixture,'Overlay changed externally; preserve it for review.'
  makefile.write_bytes(original);target.unlink();receipt['source_overlay_restored']=True
  assert all(digest(base/f)==h for f,h in protected.items());receipt['canonical_cpu_artifacts_unchanged']=True
  (log/'result.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt))
