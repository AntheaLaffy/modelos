#!/usr/bin/env python3
"""Compile one measurement TU and relink a private copy of an existing build.

The production source/build remains untouched. Reuse its exact config, compiled
objects and compiler command; do not build a new tracer or execute GPU work.
"""
import fcntl,json,os,shutil,subprocess,sys,time
from pathlib import Path
BASE=Path('/workspaces/hw/capacity-native');ORIGINAL=Path('/workspaces/build/core-strata/native-restore/native');SOURCE=Path('/workspaces/build/core-strata/native-restore/linux');HERE=Path(__file__).resolve().parent

def main():
 BASE.mkdir(parents=True,exist_ok=True);result=dict(pass_=False,start=time.time())
 try:
  with Path('/workspaces/build/core-strata/cpu-build.lock').open('a')as lock:
   fcntl.flock(lock,fcntl.LOCK_SH)
   out=BASE/'out'
   if not out.exists():shutil.copytree(ORIGINAL,out,symlinks=True)
   # Preserve source paths/command hashes so unchanged objects are not rebuilt.
   (out/'Makefile').write_text(f'export KBUILD_OUTPUT = {out}\ninclude {SOURCE}/Makefile\n')
   original=(SOURCE/'init/modelos_l1/probe.c').read_text()
   original=original.replace('static int __init modelos_l1_probe(void)','\n#include "'+str(HERE/'capacity-native.h')+'"\nstatic int __init modelos_l1_probe(void)')
   anchor='    CALL("replay-resources",modelos_l1_resources(stack,client,device,subdevice));'
   assert original.count(anchor)==1
   original=original.replace(anchor,'    hw_capacity_native(stack,client,subdevice);\n    return 0; /* retain initialized RM only; no model allocations */\n'+anchor)
   src=BASE/'probe.c';src.write_text(original)
   command=(out/'init/modelos_l1/.probe.o.cmd').read_text().splitlines()[0].split(':=',1)[1].strip()
   command=command.replace(str(SOURCE/'init/modelos_l1/probe.c'),str(src))
   tc='/workspaces/serve/toolchain';tools='/workspaces/build/core-strata/root'
   env=dict(os.environ,PATH=f'{tc}/usr/lib/llvm-19/bin:{tc}/usr/bin:{tools}/usr/bin:/usr/local/cargo/bin:/usr/bin:/bin',LD_LIBRARY_PATH=f'{tc}/usr/lib/x86_64-linux-gnu:{tools}/usr/lib/x86_64-linux-gnu',TMPDIR=str(BASE),BISON_PKGDATADIR=f'{tools}/usr/share/bison',HOSTCFLAGS=f'-I{tc}/usr/include',HOSTLDFLAGS=f'-L{tc}/usr/lib/x86_64-linux-gnu',C_INCLUDE_PATH=f'{tc}/usr/include:{tc}/usr/include/x86_64-linux-gnu',LIBRARY_PATH=f'{tc}/usr/lib/x86_64-linux-gnu:{tools}/usr/lib/x86_64-linux-gnu')
   subprocess.run(['bash','-c',command],cwd=out,env=env,check=True)
   nv='/workspaces/src/nvidia-modelos'
   flags=subprocess.check_output(['sh',nv+'/kernel-open/conftest.sh','clang','x86_64',str(SOURCE),str(ORIGINAL),'build_cflags'],env=env,text=True).strip()+f' -I{ORIGINAL}/drivers/modelos-nvidia -I{nv}/kernel-open'
   subprocess.run(['make','-C',str(SOURCE),'O='+str(out),'LLVM=1','-j4','IGNORE_CC_MISMATCH=1','NV_CFLAGS_FROM_CONFTEST='+flags,'bzImage','vmlinux'],env=env,check=True)
   # LTO would discard the string if Kbuild replaced the instrumented object.
   data=(out/'vmlinux').read_bytes();assert b'HW_CAPACITY_READY'in data,'Probe was rebuilt from the production source; refusing to boot'
   result.update(pass_=True,kernel=str(out/'arch/x86/boot/bzImage'),boundary='existing ModelOS Strata config/objects, measurement-only early return after RM initialization before replay/model allocation')
 except BaseException as e:result['error']=repr(e)
 finally:result['end']=time.time();(BASE/'build-done.json').write_text(json.dumps(result,indent=2)+'\n')
 return 0 if result['pass_']else 1
if __name__=='__main__':raise SystemExit(main())
