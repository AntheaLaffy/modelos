#!/usr/bin/env python3
"""Build a timer-only kernel ablation without changing a queued guest's image.

Reuses qualified native metadata, linked production objects and model indices.
No model/disk-tier reads and no GPU lock are needed for this CPU-only build.
"""
import argparse,json,os,shutil,subprocess
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,default=Path('/workspaces/build/core-strata/native-restore'));p.add_argument('--out',type=Path,default=Path('/workspaces/build/core-strata/native-restore-highres'));a=p.parse_args()
state=Path('/workspaces/build/core-strata');repo=Path(__file__).resolve().parents[2]
assert a.source.resolve().is_relative_to(state) and a.out.resolve().is_relative_to(state) and a.source.resolve()!=a.out.resolve()
manifest=json.loads((a.source/'restore.json').read_text());assert manifest['tcp'] and not manifest.get('high_res_timers',False)
assert not a.out.exists(),'preserve an existing candidate rather than overwrite it'
a.out.mkdir();src=a.source/'linux';out=a.out/'native'
subprocess.run(['cp','-a','--reflink=auto',str(a.source/'native'),str(out)],check=True)
for name in ('Makefile','source'):(out/name).unlink(missing_ok=True)
subprocess.run([str(src/'scripts/config'),'--file',str(out/'.config'),'-e','HIGH_RES_TIMERS'],check=True)
env=dict(os.environ,TMPDIR=str(state/'tmp'),PATH='/workspaces/serve/toolchain/usr/lib/llvm-19/bin:'+str(state/'root/usr/bin')+':'+os.environ['PATH'],LD_LIBRARY_PATH='/workspaces/serve/toolchain/usr/lib/x86_64-linux-gnu:'+str(state/'root/usr/lib/x86_64-linux-gnu'),BISON_PKGDATADIR=str(state/'root/usr/share/bison'),HOSTCFLAGS='-I/workspaces/serve/toolchain/usr/include',HOSTLDFLAGS='-L/workspaces/serve/toolchain/usr/lib/x86_64-linux-gnu')
def make(*args):subprocess.run(['make','-C',str(src),'O='+str(out),'LLVM=1',*args],env=env,check=True)
make('olddefconfig');make('-j4','prepare')
nv=Path('/workspaces/src/nvidia-modelos');flags=subprocess.check_output(['sh',str(nv/'kernel-open/conftest.sh'),'clang','x86_64',str(src),str(out),'build_cflags'],env=env,text=True).strip()
flags+=' -I'+str(out/'drivers/modelos-nvidia')+' -I'+str(nv/'kernel-open')
make('-j4','IGNORE_CC_MISMATCH=1','NV_CFLAGS_FROM_CONFTEST='+flags,'bzImage','vmlinux')
assert 'CONFIG_HIGH_RES_TIMERS=y' in (out/'.config').read_text()
with (a.out/'entry-audit.json').open('w') as f:subprocess.run(['python3',str(repo/'kernel/audit-entry.py'),str(out/'vmlinux')],stdout=f,check=True)
manifest['high_res_timers']=True;manifest['boundary']+='; HIGH_RES_TIMERS enabled, same production objects and captured metadata'
# Original indices and raw payload are shared read-only, not copied.
assert Path(manifest['raw']).exists() and Path(manifest['indices']).exists()
(a.out/'restore.json').write_text(json.dumps(manifest)+'\n')
print('STRATA_TIMER_KERNEL_BUILT',a.out,flush=True)
