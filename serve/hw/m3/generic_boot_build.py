#!/usr/bin/env python3
"""Build the RM-free generic initialization/program diagnostic privately."""
import hashlib,json,os,shutil,subprocess,time
from pathlib import Path
from compile_boot import compile
from generic_consumer import generate
HERE=Path(__file__).resolve().parent;BASE=Path('/workspaces/hw/m3')
SRC=BASE/'generic-linux'
BATCH=int(os.environ.get('M3_GENERIC_BATCH','1'));assert BATCH in(1,64)
NATIVE=BASE/('generic64-build'if BATCH==64 else'generic-build')
OUT=BASE/('generic64-boot-build'if BATCH==64 else'generic-boot-build')
STATUS=BASE/('generic64-boot-build-done.json'if BATCH==64 else'generic-boot-build-done.json')
CAPTURE=Path('/workspaces/hw/m3-generic64-capture-r3'if BATCH==64 else'/workspaces/hw/m3-generic-capture-r4')
ORACLE=Path('/workspaces/serve/dma-account-r6/image/text-reference.json'if BATCH==64 else'/workspaces/serve/m1-chunk-runtime-r1/image/text-reference.json')
def main():
 r=dict(pass_=False,start=time.time(),diagnostic=True,rm_linked=False,token_gate=False)
 try:
  producer=json.loads((BASE/('generic64-build-done.json'if BATCH==64 else'generic-build-done.json')).read_text());assert producer['pass_']
  for name,digest in producer['headers'].items():
   content=(NATIVE/'init/modelos_l1'/name).read_bytes()
   if name=='image-restore.h':
    # Producer metadata pins the original provider before its two recorder
    # calls are inserted. Normalize only those exact instrumentation edits.
    content=content.replace(b'#include "generic-engine.h"\n#include "generic_capture.h"',b'#include "generic-engine.h"').replace(b' if(status==NV_OK){m3_generic_capture(c);status=generic_attach(c,source);}',b' if(status==NV_OK)status=generic_attach(c,source);')
   assert hashlib.sha256(content).hexdigest()==digest,('Producer input changed',name)
  if not OUT.exists():
   shutil.copytree(NATIVE,OUT,symlinks=True)
   for name in ['Makefile','source']:(OUT/name).unlink(missing_ok=True)
  target=SRC/'init/modelos_m3_boot';target.mkdir(exist_ok=True)
  data=OUT/'init/modelos_m3_boot';data.mkdir(exist_ok=True)
  r['adapter']=generate(NATIVE,CAPTURE,data,ORACLE,check_ids=os.environ.get('M3_SKIP_ID_GATE')!='1')
  shutil.copyfile(data/'production.c',target/'production.c')
  shutil.copyfile(HERE/'boot.c',target/'boot.c');shutil.copyfile(HERE/'runtime.h',target/'runtime.h')
  plan=BASE/('generic64-boot-plan.bin'if BATCH==64 else'generic-boot-plan.bin')
  r['plan']=compile(CAPTURE/'a/tape.bin',plan,full=True,peer=CAPTURE/'b/tape.bin',literal_reads=True,generic=True)
  (target/'plan.S').write_text('.section .rodata,"a"\n.balign 8\n.global m3_boot_begin,m3_boot_end\nm3_boot_begin:\n.incbin "'+str(plan)+'"\nm3_boot_end:\n.section .note.GNU-stack,"",@progbits\n')
  (target/'Makefile').write_text('obj-y += boot.o plan.o production.o\nccflags-y += -I$(obj) -Wno-unused-function\n')
  mk=SRC/'init/Makefile';s=mk.read_text();line='obj-$(CONFIG_MODELOS_M3_BOOT) += modelos_m3_boot/'
  if line not in s:mk.write_text(s+'\n'+line+'\n')
  p=SRC/'init/Kconfig';s=p.read_text()
  if 'config MODELOS_M3_BOOT\n'not in s:s+='\nconfig MODELOS_M3_BOOT\n bool "M3 RM-free bring-up"\n depends on MODELOS_KERNEL_ONLY && PCI\n'
  if 'config MODELOS_M3_GENERIC\n'not in s:s+='\nconfig MODELOS_M3_GENERIC\n bool "M3 generic production initialization diagnostic"\n depends on MODELOS_M3_BOOT\n'
  p.write_text(s)
  shutil.copyfile(NATIVE/'.config',OUT/'.config');config=SRC/'scripts/config'
  for k in ['MODELOS_NVIDIA','MODELOS_L1','MODELOS_L1_QWEN','MODELOS_SERVE']:
   subprocess.run([str(config),'--file',str(OUT/'.config'),'--disable',k],check=True)
  for k in ['MODELOS_M3_BOOT','MODELOS_M3_GENERIC']:
   subprocess.run([str(config),'--file',str(OUT/'.config'),'--enable',k],check=True)
  subprocess.run([str(config),'--file',str(OUT/'.config'),'--set-str','EXTRA_FIRMWARE',''],check=True)
  if os.environ.get('M3_GENERIC_HTTP')=='1':
   from generic_http import install
   bindings=None
   if BATCH==64:
    bindings=BASE/'generic64-core'
    if not bindings.exists():shutil.copytree(SRC/'init/modelos_serve/core',bindings)
    assert 'max_batch:64' in (bindings/'image.rs').read_text(),'B64 core bindings changed'
   r.update(install(SRC,OUT,bindings,dict(payload=producer['payload'],code_sha256=producer['headers']['state-data.h'])),http=True)
   for k in ['NET','INET','VIRTIO_NET','VIRTIO_PCI']:
    subprocess.run([str(config),'--file',str(OUT/'.config'),'--disable',k],check=True)
   for k in ['MODELOS_SERVE','MODELOS_POLL_NET']:
    subprocess.run([str(config),'--file',str(OUT/'.config'),'--enable',k],check=True)

  tc='/workspaces/serve/toolchain';tools='/workspaces/build/core-strata/root';lib=tc+'/usr/lib/x86_64-linux-gnu'
  env=dict(os.environ,PATH=f'{tc}/usr/lib/llvm-19/bin:{tc}/usr/bin:{tools}/usr/bin:/usr/local/cargo/bin:/usr/bin:/bin',LD_LIBRARY_PATH=f'{lib}:{tools}/usr/lib/x86_64-linux-gnu',HOSTCFLAGS=f'-I{tc}/usr/include',HOSTLDFLAGS=f'-L{lib}',C_INCLUDE_PATH=f'{tc}/usr/include:{tc}/usr/include/x86_64-linux-gnu',LIBRARY_PATH=lib,TMPDIR=str(BASE),BISON_PKGDATADIR=f'{tools}/usr/share/bison')
  for args in [['olddefconfig'],['-j4','bzImage','vmlinux']]:
   subprocess.run(['make','-C',str(SRC),'O='+str(OUT),'LLVM=1',*args],env=env,check=True)
  nm=subprocess.check_output([tc+'/usr/lib/llvm-19/bin/llvm-nm',str(OUT/'vmlinux')],env=env,text=True)
  forbidden=['RmInitAdapter','Nv04Alloc','Nv04Control','modelos_rm_alloc','kgspSendRpc_IMPL','nv_kmem_cache_alloc_stack']
  assert not [n for n in forbidden if n in nm]
  assert '# CONFIG_MODELOS_NVIDIA is not set'in(OUT/'.config').read_text()
  kernel=OUT/'arch/x86/boot/bzImage';r.update(pass_=True,kernel=str(kernel),kernel_sha256=hashlib.sha256(kernel.read_bytes()).hexdigest(),payload=producer['payload'],payload_bytes=producer['payload_bytes'],absent_symbols=forbidden)
 except BaseException as e:r['error']=repr(e)
 finally:r['end']=time.time();STATUS.write_text(json.dumps(r,indent=2)+'\n')
 return 0 if r['pass_']else 1
if __name__=='__main__':raise SystemExit(main())
