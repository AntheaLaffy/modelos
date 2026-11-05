#!/usr/bin/env python3
"""Build/run a CPU-only fixed-role activation Step milestone, not M5 serving."""
import argparse,hashlib,importlib.util,json,os,re,shutil,subprocess,time
from pathlib import Path

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--root',type=Path,required=True)
p.add_argument('--end-marker',type=Path,required=True)
p.add_argument('--linux',type=Path,default=Path('/workspaces/trim/linux'))
p.add_argument('--base',type=Path,default=Path('/workspaces/trim/build'))
p.add_argument('--expert-source',type=Path,help='Source capture for fixed-role production expert phases')
p.add_argument('--ple-source',type=Path,help='Source capture for a disk -> production PLE worker component gate')
a=p.parse_args();assert not (a.ple_source and a.expert_source);cpu_source=a.ple_source or a.expert_source;repo=Path(__file__).resolve().parents[2];ok=False;error=None;stage='build'
assert a.root.resolve().is_relative_to('/workspaces/build/core-step')
assert a.end_marker.resolve().is_relative_to('/workspaces/build/core-strata/jobs') and not a.end_marker.exists()
a.root.mkdir(parents=True,exist_ok=True);(a.root/'tmp').mkdir(exist_ok=True)
env=dict(os.environ,TMPDIR=str(a.root/'tmp'),RUSTC_BOOTSTRAP='1',CARGO_TARGET_DIR=str(a.root/'rust'),
 RUSTFLAGS='-Zunstable-options -Zplt=yes -Cforce-unwind-tables=no -Cpanic=immediate-abort -Crelocation-model=static -Ccode-model=kernel -Cno-redzone=yes -Cjump-tables=no',
 PATH='/workspaces/serve/toolchain/usr/lib/llvm-19/bin:/workspaces/build/core-strata/root/usr/bin:'+os.environ['PATH'],
 LD_LIBRARY_PATH='/workspaces/serve/toolchain/usr/lib/x86_64-linux-gnu:/workspaces/build/core-strata/root/usr/lib/x86_64-linux-gnu',
 BISON_PKGDATADIR='/workspaces/build/core-strata/root/usr/share/bison',
 HOSTCFLAGS='-I/workspaces/serve/toolchain/usr/include',HOSTLDFLAGS='-L/workspaces/serve/toolchain/usr/lib/x86_64-linux-gnu')
try:
 manifest=json.loads((a.base/'init/modelos_role/image.json').read_text())
 oracle=next(q for q in Path('/workspaces/serve').glob('*/text-reference.json')
             if hashlib.sha256(q.read_bytes()).hexdigest()==manifest['oracle_sha256'])
 source=a.root/'linux';out=a.root/'native'
 pin=next(line.split('=',1)[1] for line in (repo/'serve/sources.env').read_text().splitlines() if line.startswith('LINUX_COMMIT='))
 if not source.exists():subprocess.run(['git','-C',str(a.linux),'worktree','add','--detach',str(source),pin],check=True)
 assert subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip()==pin
 disk=a.base/'init/modelos_role/image.raw'
 if cpu_source:
  spec=importlib.util.spec_from_file_location('ple_fixture',repo/('serve/core/role-expert-fixture.py' if a.expert_source else 'serve/core/role-ple-fixture.py'))
  fixture=importlib.util.module_from_spec(spec);spec.loader.exec_module(fixture)
  disk=fixture.prepare(repo,a.root,a.base,cpu_source)
 subprocess.run(['cargo','build','--release','--target=x86_64-unknown-none','-Zbuild-std=core',
                 '--manifest-path',str(repo/'serve/core/role-step/Cargo.toml')]+(['--features','expert-workers' if a.expert_source else 'cpu-worker'] if cpu_source else []),env=env,check=True)
 out.mkdir(exist_ok=True);target=out/'init/modelos_role';target.mkdir(parents=True,exist_ok=True)
 subprocess.run(['ld.lld','-r','--gc-sections','-u','mos_core_role_disk_bind','-u','mos_core_role_disk_post','-u','mos_core_role_disk_poll','-u','mos_core_role_moves_post',
   *(['-u','mos_core_role_worker_init','-u','mos_core_role_worker_poll','-u','mos_core_role_disk_cpu_post'] if cpu_source else []),
   *(['-u','mos_strata_role_phase_bind','-u','mos_strata_role_phase_workers','-u','mos_strata_role_worker_poll','-u','mos_strata_role_tasks','-u','mos_strata_role_phase_stop','-u','mos_strata_role_phase_stopped'] if a.expert_source else []),
   str(a.root/'rust/x86_64-unknown-none/release/libmodelos_role_step.a'),'-o',str(target/'core_step.o')],env=env,check=True)
 image=source/'init/modelos_role/image.c';text=image.read_text()
 if 'ROLE_STEP_ACTIVATION' not in text:
  text='#include "role-step.h"\n'+text
  old=''' for(i=0;i<image.segments;i++){
  struct role_image_segment *s=&image.segment[i];void *target=role_va(s->physical);
  ret=mos_strata_disk_read(disk,s->sector,target,(s->bytes+511)&~511UL);if(ret)goto out;'''
  new=''' struct mos_core_disk_segment transfers[4];
 for(i=0;i<image.segments;i++){
  struct role_image_segment *s=&image.segment[i];
  transfers[i]=(struct mos_core_disk_segment){s->sector,(u64)role_va(s->physical),s->bytes};
 }
 ret=mos_core_role_disk_bind(disk);if(ret)goto out;
 ret=mos_core_role_disk_post(1,transfers,image.segments);if(ret)goto out;
 do{ret=mos_core_role_disk_poll();if(!ret)role_pause();}while(!ret);
 if(ret<0)goto out;ret=0;
 role_puts("ROLE_STEP_ACTIVATION disk_ops=post_poll full_fence=1 segments=");role_hex(image.segments);role_puts("\\n");
 for(i=0;i<image.segments;i++){
  struct role_image_segment *s=&image.segment[i];void *target=role_va(s->physical);'''
  assert text.count(old)==1;text=text.replace(old,new)
  text+='\nvoid __attribute__((noreturn)) mos_core_role_panic(void){role_puts("ROLE_STEP_PANIC\\n");role_halt();}\n'
  image.write_text(text)
 text=image.read_text().replace('\n mos_strata_disk_close(disk);return ret;','\n if(ret)mos_strata_disk_close(disk);return ret;')
 text=text.replace('(s->bytes+511)&~511UL};','s->bytes};')
 image.write_text(text)
 make=source/'init/modelos_role/Makefile';text=make.read_text()
 if 'core_step.o' not in text:make.write_text(text+'\nobj-y += core_step.o\n')
 if cpu_source:
  if a.expert_source:fixture.patch(source,repo,a.root);fixture.link(env,target,a.root)
  else:fixture.patch(source,repo)
  if not a.expert_source:subprocess.run(['ld.lld','-r','--gc-sections','-u','mos_strata_ple_decode_iq4',
   '/workspaces/build/core-strata/cpu-ple/ple.o','-o',str(target/'ple_kernel.o')],env=env,check=True)
 if 'role-runtime.o' in (source/'init/modelos_role/Makefile').read_text():
  if a.expert_source:fixture.build_runtime(repo,a.root,env)
  else:subprocess.run(['bash',str(repo/'kernel/role/build-runtime.sh'),str(a.root/'role-runtime')],env=env,check=True)
  shutil.copyfile(a.root/'role-runtime/role-runtime.o',target/'role-runtime.o')
 shutil.copyfile(a.base/'.config',out/'.config')
 shutil.copyfile(a.base/'init/modelos_role/text-aot.o',target/'text-aot.o')
 command=['make','-C',str(source),'O='+str(out),'LLVM=1','MODELOS_TEXT_SOURCE='+str(repo/'serve/cpu-text'),'MODELOS_CORE_SOURCE='+str(repo/'serve/core')]
 subprocess.run(command+['olddefconfig'],env=env,check=True)
 subprocess.run(command+['-j4','bzImage'],env=env,check=True)
 stage='cpu-role-guest';run=a.root/'run'
 subprocess.run(['python3',str(repo/'kernel/test-role.py'),str(out/'arch/x86/boot/bzImage'),str(run),
  '--disk',str(disk),'--oracle',str(oracle),'--requests','3'],env=env,check=True)
 log=(run/'eval-boot.log').read_text(errors='replace')
 assert 'ROLE_STEP_ACTIVATION disk_ops=post_poll full_fence=1 ' in log and 'ROLE_STEP_PANIC' not in log
 if a.ple_source:assert 'ROLE_STEP_CPU_PLE rows=16 bytes=10240 source_exact=pass fixed_core=1 fpu=left_on' in log
 if a.expert_source:
  assert 'ROLE_STEP_CPU_EXPERT production_rows=source_exact fixed_workers=2 fpu=left_on' in log
  phase_roles=[(int(rows,16),int(workers,16)) for rows,workers in re.findall(r'ROLE_EXPERT_PHASE rows=(0x[0-9a-f]+) workers=(0x[0-9a-f]+)',log)]
  assert phase_roles==[(1280,1),(5120,2)],phase_roles
  assert log.count('runtime_step=1 shared_object_memory=1')==3
 result=json.loads((run/'result.json').read_text())
 result.update(diagnostic=True,final_table_eligible=False,
   boundary='CPU-only fixed-role guest, shared launcher, 4 vCPUs/2048 MiB; disk activation Step; production tokenizer/HTTP over COM2; checked fixture with no model computation, GPU or TCP; exact fixture input/output IDs and text; functional only, no storage-rate claim',
   activation='Image payload segments through Rust Step/DiskDevice and polled virtio post/poll; header read remains boot-only')
 if a.ple_source:
  result.update(cpu_component='16 real cold IQ4_NL rows, 10240 decoded bytes exact against source engine capture; linked production decoder on fixed AP role with FPU left on, no kthread; disk -> CPU dependency in one activation Step; no model/GPU/TCP performance', fixture=str(a.root/'ple-fixture.json'))
 if a.expert_source:
  result.update(cpu_component='Process-free production dispatcher adapter and unchanged row kernels; runtime role allocation by routed row count; descriptor rings and child Steps, FPU left on; exact bytes against same-object Linux control', phase_roles=phase_roles, runtime_moves='Three 137-byte CPU Move Steps using the original M4 ObjectMemory and rotating core roles; fenced before commit/free; no full model/GPU/TCP performance', fixture=str(a.root/'expert-fixture.json'))
 (run/'result.json').write_text(json.dumps(result,indent=2)+'\n');ok=True
except BaseException as exc:error=repr(exc);raise
finally:
 tmp=a.end_marker.with_suffix('.new');tmp.write_text(json.dumps(dict(returncode=0 if ok else 1,stage=stage,root=str(a.root),error=error))+'\n');tmp.replace(a.end_marker)
