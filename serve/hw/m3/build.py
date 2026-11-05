#!/usr/bin/env python3
"""CPU-only capture build. The final RM-free image is a separate target."""
import hashlib,json,os,shutil,subprocess,time
from pathlib import Path
from extend_capture import extend
B=Path('/workspaces/hw/m3');NV=B/'driver';SRC=B/'linux';OUT=B/'build'
result=dict(pass_=False,start=time.time(),role='full-RM capture producer, not M3(a)')
try:
 here=Path(__file__).resolve().parent
 shutil.copyfile(here/'capture.c',SRC/'init/modelos_m3/capture.c')
 shutil.copyfile(here/'modelos_m3.h',SRC/'include/linux/modelos_m3.h')
 extend(SRC,NV)
 tc='/workspaces/serve/toolchain';tools='/workspaces/build/core-strata/root';lib=tc+'/usr/lib/x86_64-linux-gnu'
 env=dict(os.environ,PATH=f'{tc}/usr/lib/llvm-19/bin:{tc}/usr/bin:{tools}/usr/bin:/usr/local/cargo/bin:/usr/bin:/bin',LD_LIBRARY_PATH=f'{lib}:{tools}/usr/lib/x86_64-linux-gnu',HOSTCFLAGS=f'-I{tc}/usr/include',HOSTLDFLAGS=f'-L{lib}',C_INCLUDE_PATH=f'{tc}/usr/include:{tc}/usr/include/x86_64-linux-gnu',LIBRARY_PATH=lib,TMPDIR=str(B),BISON_PKGDATADIR=f'{tools}/usr/share/bison')
 subprocess.run(['make','-C',str(SRC),'O='+str(OUT),'LLVM=1','olddefconfig'],env=env,check=True)
 subprocess.run(['make','-C',str(SRC),'O='+str(OUT),'LLVM=1','-j4','prepare'],env=env,check=True)
 subprocess.run(['make','-C',str(NV),'-j4','kernel-open/nvidia/nv-kernel.o_binary'],env=env,check=True)
 flags=subprocess.check_output(['sh',str(NV/'kernel-open/conftest.sh'),'clang','x86_64',str(SRC),str(OUT),'build_cflags'],env=env,text=True).strip()+f' -I{OUT}/drivers/modelos-nvidia -I{NV}/kernel-open'
 subprocess.run(['make','-C',str(SRC),'O='+str(OUT),'LLVM=1','-j4','IGNORE_CC_MISMATCH=1','NV_CFLAGS_FROM_CONFTEST='+flags,'drivers/modelos-nvidia/'],env=env,check=True)
 subprocess.run(['make','-C',str(SRC),'O='+str(OUT),'LLVM=1','-j4','IGNORE_CC_MISMATCH=1','NV_CFLAGS_FROM_CONFTEST='+flags,'bzImage','vmlinux'],env=env,check=True)
 kernel=OUT/'arch/x86/boot/bzImage';result.update(pass_=True,kernel=str(kernel),kernel_sha256=hashlib.sha256(kernel.read_bytes()).hexdigest(),config_sha256=hashlib.sha256((OUT/'.config').read_bytes()).hexdigest())
except BaseException as e:result['error']=repr(e)
finally:result['end']=time.time();(B/'build-done.json').write_text(json.dumps(result,indent=2)+'\n')
raise SystemExit(0 if result['pass_']else 1)
