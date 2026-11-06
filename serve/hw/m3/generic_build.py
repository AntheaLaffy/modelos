#!/usr/bin/env python3
"""Snapshot generated production inputs; build a PRIVATE full-RM producer.

Does not open capture/evidence directories or run the image compiler. Shared
cache files are read only under its lock. The existing payload is symlinked,
never duplicated. This is initialization capture, not checkpoint (b).
"""
import fcntl,hashlib,json,os,re,shutil,subprocess,time
from pathlib import Path
HERE=Path(__file__).resolve().parent
BASE=Path('/workspaces/hw/m3');SRC=BASE/'generic-linux'
BATCH=int(os.environ.get('M3_GENERIC_BATCH','1'));assert BATCH in(1,64)
OUT=BASE/('generic64-build'if BATCH==64 else'generic-build')
IMAGE=Path('/workspaces/serve/dma-account-r6/image')if BATCH==64 else None
STATUS=BASE/('generic64-build-done.json'if BATCH==64 else'generic-build-done.json')
CACHE=Path('/workspaces/serve/generic-build-cache')
PAYLOAD=IMAGE/'memory.bin'if IMAGE else Path('/workspaces/serve/m1-chunk-runtime-r1/image/memory.bin')
def main():
 result=dict(pass_=False,start=time.time(),diagnostic=True,rm_linked=True,token_gate=False)
 try:
  if not SRC.exists():
   pin=subprocess.check_output(['git','-C',str(BASE/'linux'),'rev-parse','HEAD'],text=True).strip()
   subprocess.run(['git','-C',str(BASE/'linux'),'worktree','add','--detach',str(SRC),pin],check=True)
   for name in ['arch/x86/kernel/setup.c','include/linux/modelos_m3.h']:
    shutil.copyfile(BASE/'linux'/name,SRC/name)
   shutil.copytree(BASE/'linux/init/modelos_m3',SRC/'init/modelos_m3',dirs_exist_ok=True)
   with(SRC/'init/Makefile').open('a')as f:f.write('\nobj-y += modelos_m3/\n')
   (SRC/'drivers/modelos-nvidia').symlink_to(BASE/'driver/kernel-open')
  if not OUT.exists():
   shutil.copytree(BASE/'build',OUT,symlinks=True)
   for name in ['Makefile','source']:(OUT/name).unlink(missing_ok=True)
  # Production has more channel contexts than the integer fixture. This is
  # a capture-only reservation,not measured model memory consumption.
  header=SRC/'include/linux/modelos_m3.h'
  header.write_text((HERE/'modelos_m3.h').read_text().replace('#define M3_TAPE_SIZE (512ULL<<20)','#define M3_TAPE_SIZE (2ULL<<30)'))
  if BATCH==64:
   from generic_inputs import install
   assert install(IMAGE,BASE/'generic64-image',SRC,OUT)==64
   target=OUT/'init/modelos_l1'
   with(CACHE/'build.lock').open('a')as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    for name in ['l1-image.h','l1-plan.h']:
     shutil.copyfile(CACHE/'native/init/modelos_l1'/name,target/name)
   # The existing generic compiler uses the same platform root/VA trace.
   # Retain the stock probe that our producer already instruments below.
   shutil.copyfile(CACHE/'linux/init/modelos_l1/probe.c',SRC/'init/modelos_l1/probe.c')
   shutil.copyfile(CACHE/'linux/include/linux/modelos_gpu.h',SRC/'include/linux/modelos_gpu.h')
   (OUT/'init/modelos_serve').mkdir(exist_ok=True)
   shutil.copyfile(SRC/'init/modelos_serve/core.h',OUT/'init/modelos_serve/core.h')
  else:
   # Snapshot code and matching generated data atomically; NEVER edit cache.
   with(CACHE/'build.lock').open('a')as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    shutil.copyfile(CACHE/'linux/include/linux/modelos_gpu.h',SRC/'include/linux/modelos_gpu.h')
    for name in ['replay.c','probe.c','Makefile']:
     shutil.copyfile(CACHE/'linux/init/modelos_l1'/name,SRC/'init/modelos_l1'/name)
    target=OUT/'init/modelos_l1'
    for name in ['l1-image.h','l1-plan.h','state-data.h','family-data.h','generic-engine.h','image-restore.h']:
     shutil.copyfile(CACHE/'native/init/modelos_l1'/name,target/name)
    (OUT/'init/modelos_serve').mkdir(exist_ok=True)
    shutil.copyfile(CACHE/'linux/init/modelos_serve/core.h',OUT/'init/modelos_serve/core.h')
  n=int(re.search(r'#define STATE_IMAGE_BYTES (\d+)ULL',(target/'state-data.h').read_text())[1])
  assert PAYLOAD.stat().st_size==n,('Payload/layout mismatch',n,PAYLOAD.stat().st_size)
  result.update(payload=str(PAYLOAD),payload_bytes=n,headers={p.name:hashlib.sha256(p.read_bytes()).hexdigest()for p in target.glob('*.h')if p.name in ['family-data.h','state-data.h','generic-engine.h','image-restore.h']})
  # Do not retain the old integer test or call a service scheduler. Construct
  # the existing generic provider, with its existing production setup packets.
  p=target/'image-restore.h';s=p.read_text();anchor=' if(status==NV_OK)status=generic_attach(c,source);';assert s.count(anchor)==1
  s=s.replace('#include "generic-engine.h"','#include "generic-engine.h"\n#include "generic_capture.h"')
  s=s.replace(anchor,' if(status==NV_OK){status=m3_generic_capture(c);if(status==NV_OK)status=generic_attach(c,source);}')
  p.write_text(s)
  for header in ['generic_capture.h','producer-arena.h','placement.h']:
   shutil.copyfile(HERE/header,target/header)
  p=SRC/'init/modelos_l1/probe.c';s=p.read_text();anchor='    status=NV_OK;\n#ifdef CONFIG_MODELOS_L1_TCP';assert s.count(anchor)==1
  s=s.replace(anchor,'    pr_info("M3_GENERIC_CAPTURE_PASS rm_linked=1 token_gate=0\\n");\n    for(;;)schedule_timeout_uninterruptible(HZ);\n'+anchor);p.write_text(s)
  # TCP is unnecessary for this bring-up diagnostic. Keeping it off also
  # excludes retired persistent-Qwen service entry points in replay.c.
  shutil.copyfile(BASE/'build/.config',OUT/'.config')
  config=SRC/'scripts/config'
  for key in ['MODELOS_M3_BOOT','MODELOS_L1_TCP','MODELOS_L1_QWEN','MODELOS_SERVE']:
   subprocess.run([str(config),'--file',str(OUT/'.config'),'--disable',key],check=True)
  # Match the production restore's WC mapping support. Without PAT the BAR
  # alias falls back to UC and a multi-GiB initialization cannot finish.
  for key in ['MTRR','X86_PAT']:
   subprocess.run([str(config),'--file',str(OUT/'.config'),'--enable',key],check=True)
  for p in target.glob('*.o'):p.unlink()
  tc='/workspaces/serve/toolchain';tools='/workspaces/build/core-strata/root';lib=tc+'/usr/lib/x86_64-linux-gnu'
  env=dict(os.environ,PATH=f'{tc}/usr/lib/llvm-19/bin:{tc}/usr/bin:{tools}/usr/bin:/usr/local/cargo/bin:/usr/bin:/bin',LD_LIBRARY_PATH=f'{lib}:{tools}/usr/lib/x86_64-linux-gnu',HOSTCFLAGS=f'-I{tc}/usr/include',HOSTLDFLAGS=f'-L{lib}',C_INCLUDE_PATH=f'{tc}/usr/include:{tc}/usr/include/x86_64-linux-gnu',LIBRARY_PATH=lib,TMPDIR=str(BASE),BISON_PKGDATADIR=f'{tools}/usr/share/bison')
  for args in [['olddefconfig'],['-j4','prepare']]:subprocess.run(['make','-C',str(SRC),'O='+str(OUT),'LLVM=1',*args],env=env,check=True)
  nv=BASE/'driver';flags=subprocess.check_output(['sh',str(nv/'kernel-open/conftest.sh'),'clang','x86_64',str(SRC),str(OUT),'build_cflags'],env=env,text=True).strip()+f' -I{OUT}/drivers/modelos-nvidia -I{nv}/kernel-open'
  subprocess.run(['make','-C',str(SRC),'O='+str(OUT),'LLVM=1','-j4','IGNORE_CC_MISMATCH=1','NV_CFLAGS_FROM_CONFTEST='+flags,'bzImage','vmlinux'],env=env,check=True)
  kernel=OUT/'arch/x86/boot/bzImage';result.update(pass_=True,kernel=str(kernel),kernel_sha256=hashlib.sha256(kernel.read_bytes()).hexdigest())
 except BaseException as e:result['error']=repr(e)
 finally:result['end']=time.time();STATUS.write_text(json.dumps(result,indent=2)+'\n')
 return 0 if result['pass_']else 1
if __name__=='__main__':raise SystemExit(main())
