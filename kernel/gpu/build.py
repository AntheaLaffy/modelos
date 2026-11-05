#!/usr/bin/env python3
"""Assemble the qualified M3 B64 program with the M4 role platform privately."""
import argparse,hashlib,json,os,re,shutil,struct,subprocess,zlib
from pathlib import Path
REPO=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=Path('/workspaces/trim/gpu-build'));p.add_argument('--code-only',action='store_true');a=p.parse_args();OUT=a.out.resolve();SRC=Path('/workspaces/trim/linux');DATA=OUT/'init/modelos_role';GPU=DATA/'gpu';GPU.mkdir(parents=True,exist_ok=True)
M3=Path('/workspaces/hw/m3');NATIVE=M3/'generic64-build/init/modelos_l1'
def run(cmd,**kw):subprocess.run(list(map(str,cmd)),check=True,**kw)
def digest(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
# Reuse the qualified CPU adapter, not a new replay or GPU implementation.
source=M3/'generic64-boot-build/init/modelos_m3_boot'
for n in ['state-data.h','family-data.h','generic-engine.h','request-fixture.h']:shutil.copyfile(source/n,GPU/n)
header=(REPO/'serve/core/core.h').read_text().replace('mos_engine_batch(u32 phase,const','mos_engine_batch(u32 phase,u32 count,const');(GPU/'core.h').write_text(header)
# The production family is immutable. Only the platform include changes.
pth=GPU/'generic-engine.h';s=pth.read_text().replace('#include "../modelos_serve/core.h"','#include "core.h"').replace('modelos_l1_serving()&&!current->mm','modelos_l1_serving()');pth.write_text(s)
prod=(source/'production.c').read_text();prod=re.sub(r'^#include <[^>]+>\n','',prod,flags=re.M);prod='#include "platform.h"\n'+prod
start=prod.index(' // Diagnostic:use the production Engine entry points') if ' // Diagnostic:use the production Engine entry points'in prod else -1
if start>=0:
 end=prod.index(' return 0;\n}',start);prod=prod[:start]+' pr_info("M3_GENERIC_SERVICE_READY rm_linked=0 boot_request_fixture=0\\n");\n'+prod[end:]
(GPU/'production.c').write_text(prod)
s=(REPO/'serve/hw/m3/boot.c').read_text();s=re.sub(r'^#include <[^>]+>\n','',s,flags=re.M);s='#include "platform.h"\n'+s
s=s.replace('extern const u8 m3_boot_begin[],m3_boot_end[];','extern const u8 *m3_boot_begin,*m3_boot_end;')
a0=s.index('static atomic_t irq_events');b=s.index('static u64 clock_store_pair',a0);s=s[:a0]+'static int irq_events;\n'+s[b:]
s=s.replace('static int __init boot(void)','int m3_role_boot(void)').replace('m3_msix(gpu)','role_gpu_msix(gpu)').replace('atomic_read(&irq_events)','irq_events').replace(' return 0; /* Failed diagnostic leaves serial live for teardown, no retry. */',' return rc;').replace('late_initcall(boot);','')
a0=s.index(' {u16 ctl=0,command=0;');b=s.index(' bar=pci_iomap',a0);s=s[:a0]+s[b:]
(GPU/'boot.c').write_text(s);shutil.copyfile(REPO/'serve/hw/m3/runtime.h',GPU/'runtime.h')
s=(REPO/'serve/core/http-owner.c').read_text();s=re.sub(r'^#include <[^>]+>\n','',s,flags=re.M);s='#include "platform.h"\nvoid get_random_bytes(void *,size_t);\n'+s
s=s.replace('void mos_net_panic(void){panic("owner network invariant");}\n','')
s=s.replace('if(cpu==1){mos_owner_text_worker();return 0;}','')
s=s.replace('finished_ns=ktime_get_ns();','{finished_ns=ktime_get_ns();role_step_boundary();}',1)
s=s.replace('  rcu_all_qs();cpu_relax();','''  mos_net_flush(ktime_get_ns());
  bool quiet=!mos_in_flight()&&text_connection<0;
  if(quiet){struct mos_accounting a;mos_stats(&a);quiet=!a.live;}
  for(unsigned i=0;quiet&&i<OWNER_CONNECTIONS;i++)if(clients[i].used&&(clients[i].phase!=HEAD||clients[i].have))quiet=false;
  if(quiet)role_net_wait(mos_net_next_poll_ns(ktime_get_ns()));else cpu_relax();''')
(GPU/'owner.c').write_text(s)
for n in ['service.c','text.c','image.c']:shutil.copyfile(HERE/n,GPU/n)
shutil.copyfile(HERE/'platform.h',GPU/'platform.h');shutil.copyfile(REPO/'serve/hw/m3/modelos_m3.h',GPU/'modelos_m3.h')
# Qualified generic bridge; current object/Step implementation and GPU Op.
core=GPU/'core';shutil.copytree(M3/'generic64-core',core,dirs_exist_ok=True)
for n in ['objects.rs','memory.rs','step.rs']:shutil.copyfile(REPO/'serve/core/src'/n,core/'src'/n)
shutil.copyfile(REPO/'serve/gpu-l1/generic/gpu-step.rs',core/'gpu-step.rs')
pth=core/'src/objects.rs';pth.write_text(pth.read_text().replace('pub const SLOTS: usize = 16;', 'pub const SLOTS: usize = 64;'))
pth=core/'kernel.rs';s=pth.read_text()
if 'fn mos_prefix_flush()' not in s:
 s=s.replace('#[panic_handler]', '#[no_mangle]\npub unsafe extern "C" fn mos_prefix_flush() -> i32 { errno(service().flush_prefix()) }\n#[panic_handler]')
pth.write_text(s)
# No captured artifact or new GPU kernel is committed. Disk has tokenizer,
# original program/weights payload, and M3 typed bring-up tape.
built=json.loads((M3/'generic64-boot-build-done.json').read_text());assert built['pass_']
segments=[(1,0x300000000,Path('/workspaces/models/qwen3-0.6b/hf/tokenizer.json')),(3,0x100000000,Path(built['payload'])),(4,0x200000000,M3/'generic64-boot-plan.bin')]
arenas=[(0x10000000,512<<20,1),(0x30000000,4<<20,2),(0x40000000,512<<20,4),(0x400000000,2<<30,4)]
image=Path('/var/tmp/modelos-disk-tier/trim/image.raw');image.parent.mkdir(parents=True,exist_ok=True)
if not a.code_only:
 header=bytearray(512);struct.pack_into('<8sIIII',header,0,b'MOSGPU01',1,0,len(segments),len(arenas));sector=1;manifest=[]
 image=Path('/var/tmp/modelos-disk-tier/trim/image.raw');image.parent.mkdir(parents=True,exist_ok=True)
 with image.open('wb')as f:
  f.write(header)
  for i,(kind,pa,path)in enumerate(segments):
   crc=0;bytes_=path.stat().st_size;assert f.tell()==sector*512
   with path.open('rb')as src:
    while chunk:=src.read(4<<20):crc=zlib.crc32(chunk,crc);f.write(chunk)
   f.write(bytes((-bytes_)%512));struct.pack_into('<IIQQQII',header,24+i*40,kind,0,pa,bytes_,sector,crc,0);manifest.append(dict(kind=kind,physical=pa,bytes=bytes_,sector=sector,path=str(path),sha256=digest(path)));sector+=(bytes_+511)//512
  for i,(pa,n,kind)in enumerate(arenas):struct.pack_into('<QQII',header,344+i*24,pa,n,kind,0)
  struct.pack_into('<I',header,12,zlib.crc32(header));f.seek(0);f.write(header)
 (OUT/'image.json').write_text(json.dumps(dict(segments=manifest,arenas=arenas,disk_sha256=digest(image)),indent=2)+'\n')
link=OUT/'image.raw'
if link.is_symlink():link.unlink()
if not link.exists():link.symlink_to(image)
shutil.copyfile(REPO/'kernel/configs/modelos-role-cpu.config',OUT/'.config');run([SRC/'scripts/config','--file',OUT/'.config','--enable','MODELOS_ROLE_GPU','--enable','ACPI','--enable','EFI','--enable','EFI_STUB'])
# The same published tokenizer AOT, latest polled stack and object memory.
components=json.loads((M3/'http-components.json').read_text());text=components['components']['text-aot.bin'];assert digest(text['path'])==text['sha256'];shutil.copyfile(text['path'],DATA/'text-aot.o')
run(['bash',REPO/'kernel/role/build-runtime.sh',OUT/'role-runtime']);shutil.copyfile(OUT/'role-runtime/role-runtime.o',DATA/'role-runtime.o')
run(['bash',REPO/'serve/net/build.sh',OUT/'net-runtime']);shutil.copyfile(OUT/'net-runtime/net-stack.o',DATA/'net-stack.o')
env=dict(os.environ,CARGO_TARGET_DIR=str(OUT/'core-target'),RUSTC_BOOTSTRAP='1',RUSTFLAGS='-Zunstable-options -Zplt=yes -Cforce-unwind-tables=no -Cpanic=immediate-abort -Crelocation-model=static -Ccode-model=kernel -Cno-redzone=yes -Cjump-tables=no -Cforce-frame-pointers=yes')
run(['cargo','build','--release','--target=x86_64-unknown-none','-Zbuild-std=core','--manifest-path',core/'freestanding/Cargo.toml'],env=env)
roots='mos_init mos_admit mos_admit_batch mos_advance mos_submit mos_poll mos_in_flight mos_step_budget mos_ready_work mos_cancel mos_ack mos_stats mos_stop mos_prefix_configure mos_prefix_layout mos_prefix_flush mos_prefix_stats'.split()
run(['ld.lld','-r','--gc-sections',*[v for n in roots for v in ['-u',n]],OUT/'core-target/x86_64-unknown-none/release/libmodelos_kernel_core.a','-o',DATA/'core-runtime.o'])
run(['make','-C',SRC,'O='+str(OUT),'LLVM=1','olddefconfig'])
run(['make','-C',SRC,'O='+str(OUT),'LLVM=1','MODELOS_TEXT_SOURCE='+str(REPO/'serve/cpu-text'),'MODELOS_CORE_SOURCE='+str(REPO/'serve/core'),'MODELOS_NET_SOURCE='+str(REPO/'serve/net'),'MODELOS_ROLE_GPU_SOURCE='+str(HERE),'-j4','bzImage'])
(OUT/'build-done.json').write_text(json.dumps(dict(pass_=True,kernel=str(OUT/'arch/x86/boot/bzImage'),kernel_sha256=digest(OUT/'arch/x86/boot/bzImage'),disk=str(image),repo=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),linux=subprocess.check_output(['git','rev-parse','HEAD'],cwd=SRC,text=True).strip()),indent=2)+'\n')
