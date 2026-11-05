#!/usr/bin/env python3
"""Build an independent image that has neither NVIDIA adapter nor nv-kernel.o.

Reuse the pinned kernel tree and early physical reservations from prepare.py.
No source mutation of RM itself. Raw plan/firmware stays outside the repository.
"""
import argparse,hashlib,json,os,shutil,subprocess,time
from pathlib import Path
from compile_boot import compile
from cubin import generate
HERE=Path(__file__).resolve().parent;B=Path('/workspaces/hw/m3');SRC=B/'linux';OUT=B/'boot-build'
result=dict(pass_=False,start=time.time(),role='RM-free first GSP event diagnostic',checkpoint_a=False)
try:
 parser=argparse.ArgumentParser();parser.add_argument('--full',action='store_true');parser.add_argument('--skip-3d-warmup',action='store_true');parser.add_argument('--literal-reads',action='store_true');parser.add_argument('--fault-capture',choices=['physical','unbuffered']);parser.add_argument('--runtime-probe',action='store_true');parser.add_argument('--runtime-objects',action='store_true');parser.add_argument('--capture',type=Path,default=Path('/workspaces/hw/m3-copy-replay-r1/capture'));args=parser.parse_args()
 if args.runtime_objects:args.runtime_probe=True
 result['full_protocol']=args.full
 result['fault_capture']=args.fault_capture
 result['runtime_probe']=args.runtime_probe
 result['runtime_objects']=args.runtime_objects
 OUT.mkdir(exist_ok=True);plan=B/'boot-plan.bin';result['plan']=compile(args.capture/'a/tape.bin',plan,args.full,args.capture/'b/tape.bin',args.skip_3d_warmup,args.literal_reads,args.fault_capture,args.runtime_probe,args.runtime_objects)
 target=SRC/'init/modelos_m3_boot';target.mkdir(exist_ok=True)
 shutil.copyfile(HERE/'boot.c',target/'boot.c')
 shutil.copyfile(HERE/'runtime.h',target/'runtime.h')
 generate(SRC/'init/modelos_l1/replay.c',B/'build/init/modelos_l1/l1-image.h',target/'cubin.c')
 (target/'Makefile').write_text('obj-y += boot.o plan.o cubin.o\nobj-$(CONFIG_MODELOS_M3_RUNTIME_OBJECTS) += runtime-rust.o\n')
 (target/'plan.S').write_text('.section .rodata,"a"\n.balign 8\n.global m3_boot_begin, m3_boot_end\nm3_boot_begin:\n.incbin "'+str(plan)+'"\nm3_boot_end:\n.section .note.GNU-stack,"",@progbits\n')
 mk=SRC/'init/Makefile';s=mk.read_text();anchor='obj-$(CONFIG_MODELOS_M3_BOOT) += modelos_m3_boot/'
 if anchor not in s:mk.write_text(s+'\n'+anchor+'\n')
 cfg=SRC/'init/Kconfig';s=cfg.read_text()
 if 'config MODELOS_M3_BOOT\n'not in s:cfg.write_text(s+'\nconfig MODELOS_M3_BOOT\n bool "M3 RM-free boot replay diagnostic"\n depends on MODELOS_KERNEL_ONLY && PCI\n\n')
 s=cfg.read_text()
 if 'config MODELOS_M3_RUNTIME_OBJECTS\n'not in s:cfg.write_text(s+'\nconfig MODELOS_M3_RUNTIME_OBJECTS\n bool "M3 owner VRAM/PTE hardware fixture"\n depends on MODELOS_M3_BOOT\n\n')
 shutil.copyfile(B/'build/.config',OUT/'.config');config=SRC/'scripts/config'
 for k in ['MODELOS_NVIDIA','MODELOS_L1','MODELOS_L1_QWEN']:
  subprocess.run([str(config),'--file',str(OUT/'.config'),'--disable',k],check=True)
 subprocess.run([str(config),'--file',str(OUT/'.config'),'--enable','MODELOS_M3_BOOT'],check=True)
 subprocess.run([str(config),'--file',str(OUT/'.config'),'--enable'if args.runtime_objects else'--disable','MODELOS_M3_RUNTIME_OBJECTS'],check=True)
 subprocess.run([str(config),'--file',str(OUT/'.config'),'--set-str','EXTRA_FIRMWARE',''],check=True)
 tc='/workspaces/serve/toolchain';tools='/workspaces/build/core-strata/root';lib=tc+'/usr/lib/x86_64-linux-gnu'
 env=dict(os.environ,PATH=f'{tc}/usr/lib/llvm-19/bin:{tc}/usr/bin:{tools}/usr/bin:/usr/local/cargo/bin:/usr/bin:/bin',LD_LIBRARY_PATH=f'{lib}:{tools}/usr/lib/x86_64-linux-gnu',HOSTCFLAGS=f'-I{tc}/usr/include',HOSTLDFLAGS=f'-L{lib}',C_INCLUDE_PATH=f'{tc}/usr/include:{tc}/usr/include/x86_64-linux-gnu',LIBRARY_PATH=lib,TMPDIR=str(B),BISON_PKGDATADIR=f'{tools}/usr/share/bison')
 subprocess.run(['make','-C',str(SRC),'O='+str(OUT),'LLVM=1','olddefconfig'],env=env,check=True)
 if args.runtime_objects:
  from kernel_fixture import build
  result['rust_fixture']=str(build(HERE,OUT))
 subprocess.run(['make','-C',str(SRC),'O='+str(OUT),'LLVM=1','-j4','bzImage','vmlinux'],env=env,check=True)
 nm=subprocess.check_output([tc+'/usr/lib/llvm-19/bin/llvm-nm',str(OUT/'vmlinux')],env=env,text=True)
 # No NVIDIA adapter / RM binary and no API bridges. Keep exact check list.
 forbidden=['RmInitAdapter','Nv04Alloc','Nv04Control','modelos_rm_alloc','kgspSendRpc_IMPL','nv_kmem_cache_alloc_stack']
 found=[s for s in forbidden if s in nm];assert not found,found
 assert '# CONFIG_MODELOS_NVIDIA is not set'in(OUT/'.config').read_text()
 result.update(pass_=True,kernel=str(OUT/'arch/x86/boot/bzImage'),kernel_sha256=hashlib.sha256((OUT/'arch/x86/boot/bzImage').read_bytes()).hexdigest(),absent_symbols=forbidden,rm_linked=False)
except BaseException as e:result['error']=repr(e)
finally:result['end']=time.time();(B/'boot-build-done.json').write_text(json.dumps(result,indent=2)+'\n')
raise SystemExit(0 if result['pass_']else 1)
