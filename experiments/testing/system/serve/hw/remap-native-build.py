#!/usr/bin/env python3
"""Reuse private NR_CPUS20 audit objects; immutable serving bzImage untouched."""
import json,os,shutil,subprocess,time
from pathlib import Path
HERE=Path(__file__).resolve().parent;BASE=Path('/workspaces/hw/remap-native');IMAGE=Path('/workspaces/hw/eval-image')
BASE.mkdir(exist_ok=True);result=dict(pass_=False,start=time.time())
try:
 out=IMAGE/'native';source=(IMAGE/'linux').resolve();assert'CONFIG_NR_CPUS=20\n'in(out/'.config').read_text()
 for name in ['remap-native.h','remap-rm.h']:shutil.copyfile(HERE/name,BASE/name)
 original=(source/'init/modelos_l1/probe.c').read_text()
 original=original.replace('static int __init modelos_l1_probe(void)','\n#include "'+str(BASE/'remap-native.h')+'"\nstatic int __init modelos_l1_probe(void)')
 anchor='    CALL("replay-resources",modelos_l1_resources(stack,client,device,subdevice));';assert original.count(anchor)==1
 original=original.replace(anchor,'    status=hw_remap_rm(stack,client,device,subdevice);\n    pr_info("HW_REMAP_NATIVE_READY status=%x no_model=1\\n",status);\n    return 0; /* retain audit client until VM teardown, no active work */\n'+anchor)
 src=BASE/'probe.c';src.write_text(original)
 command=(out/'init/modelos_l1/.probe.o.cmd').read_text().splitlines()[0].split(':=',1)[1].strip();command=command.replace(str(source/'init/modelos_l1/probe.c'),str(src))
 tc='/workspaces/serve/toolchain';lib=f'{tc}/usr/lib/x86_64-linux-gnu';nv='/workspaces/src/nvidia-modelos'
 env=dict(os.environ,PATH=f'{tc}/usr/lib/llvm-19/bin:{tc}/usr/bin:/usr/local/cargo/bin:/usr/bin:/bin',LD_LIBRARY_PATH=lib,TMPDIR=str(BASE),BISON_PKGDATADIR='/workspaces/build/core-strata/root/usr/share/bison',HOSTCFLAGS=f'-I{tc}/usr/include',HOSTLDFLAGS=f'-L{lib}',C_INCLUDE_PATH=f'{tc}/usr/include:{tc}/usr/include/x86_64-linux-gnu',LIBRARY_PATH=lib)
 subprocess.run(['bash','-c',command],cwd=out,env=env,check=True)
 flags=subprocess.check_output(['sh',nv+'/kernel-open/conftest.sh','clang','x86_64',str(source),str(out),'build_cflags'],env=env,text=True).strip()+f' -I{out}/drivers/modelos-nvidia -I{nv}/kernel-open'
 subprocess.run(['make','-C',str(source),'O='+str(out),'LLVM=1','-j4','IGNORE_CC_MISMATCH=1','NV_CFLAGS_FROM_CONFTEST='+flags,'bzImage','vmlinux'],env=env,check=True)
 assert b'HW_REMAP_NATIVE_READY'in(out/'vmlinux').read_bytes(),'Private probe discarded'
 shutil.copyfile(out/'arch/x86/boot/bzImage',BASE/'bzImage');result.update(pass_=True,kernel=str(BASE/'bzImage'))
except BaseException as e:result['error']=repr(e)
finally:result['end']=time.time();(BASE/'done.json').write_text(json.dumps(result,indent=2)+'\n')
raise SystemExit(0 if result['pass_']else 1)
