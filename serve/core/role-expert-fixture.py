#!/usr/bin/env python3
"""Native fixed-role production expert phases; bounded component, no GPU model."""
import json,re,shutil,struct,subprocess,zlib
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.paths import paths


def prepare(repo,root,base,run):
    code=repo/'serve/core';out=Path('/workspaces/build/core-strata/m5-role-expert-fixture');out.mkdir(exist_ok=True)
    subprocess.run(['python3',str(Path(__file__).resolve().parents[2]/'tools/offload/build_dispatch.py')],check=True)
    subprocess.run(['python3',str(code/'strata-tier-build.py'),'--run',str(run),'--out',str(out)],check=True)
    subprocess.run(['python3',str(code/'strata-dispatch-prepare.py'),'--run',str(run),'--out',str(out),'--keep-fixture'],check=True)
    raw=(out/'dispatch-experts.bin').read_bytes();expected=(out/'dispatch-output.bin').read_bytes()
    expected_offset=(512+len(raw)+511)&~511
    payload=bytearray(struct.pack('<8s3Q',b'MOSEXP1\0',len(raw),len(expected),expected_offset))
    payload+=bytes(512-len(payload));payload+=raw;payload+=bytes(expected_offset-len(payload));payload+=expected
    disk=bytearray((base/'init/modelos_role/image.raw').read_bytes())
    assert len(payload)<=16<<20 and struct.unpack_from('<I',disk,12)[0]==2
    struct.pack_into('<I',disk,12,3)
    struct.pack_into('<Q',disk,32,0xc000000)
    struct.pack_into('<Q',disk,64,0xd000000)
    struct.pack_into('<QQQII',disk,96,0xe000000,len(payload),len(disk)//512,zlib.crc32(payload),3)
    disk+=payload;disk+=bytes(-len(disk)%512)
    struct.pack_into('<I',disk,24,0);struct.pack_into('<I',disk,24,zlib.crc32(disk[:512]))
    (root/'image.raw').write_bytes(disk)
    for name in ['strata-tier-data.h','strata-dispatch-data.h']:shutil.copyfile(out/name,root/name)
    metadata=json.loads((out/'dispatch-component.json').read_text())
    metadata.update(expected_bytes=len(expected),native_workers=2,diagnostic=True,
                    boundary='Captured routing inputs, resident CPU expert blobs; same production dispatcher/math and row phases as Linux component control; no GPU/TCP/model token gate')
    (root/'expert-fixture.json').write_text(json.dumps(metadata,indent=2)+'\n')
    # Only this builder's temporary bounded copies; the role Image now owns them.
    (out/'dispatch-experts.bin').unlink();(out/'dispatch-output.bin').unlink()
    return root/'image.raw'


def patch(source,repo,root):
    image=source/'init/modelos_role/image.c';s=image.read_text()
    if 'ROLE_STEP_CPU_EXPERT' not in s:
        s=s.replace('#include "image.h"','#include "image.h"\nextern u64 mos_core_role_expert_bind(const void *,u64);\nextern int mos_core_role_expert_check(void);\nstatic u64 expert_args;')
        s=s.replace('image.segments!=2','image.segments!=3')
        s=s.replace('  else{ret=-22;goto out;}\n }\n struct mos_core_disk_segment',
            '  else if(s->kind==3&&!expert_args)expert_args=mos_core_role_expert_bind(role_va(s->physical),s->bytes);\n  else{ret=-22;goto out;}\n }\n struct mos_core_disk_segment')
        s=s.replace('ret=mos_core_role_disk_post(1,transfers,image.segments);',
            'if(!expert_args){ret=-22;goto out;}\n if(role_reconfigure(1,ROLE_CPU,0)){ret=-5;goto out;}\n ret=mos_core_role_disk_cpu_post(1,transfers,image.segments,1,expert_args,0,1);')
        s=s.replace(' struct mos_strata_io_stats stats;',
            ' if(role_reconfigure(1,ROLE_IDLE,0)){ret=-5;goto out;}\n ret=mos_core_role_expert_check();if(ret)goto out;\n role_puts("ROLE_STEP_CPU_EXPERT production_rows=source_exact fixed_workers=2 fpu=left_on\\n");\n struct mos_strata_io_stats stats;')
        assert 'mos_core_role_expert_bind(role_va(s->physical)' in s;image.write_text(s)
    runtime=source/'init/modelos_role/runtime.c';s=runtime.read_text()
    if 'mos_strata_role_worker_poll' not in s:
        s='#include "role-step.h"\n#include "strata-role.h"\n'+s
        needle=' struct role_mailbox *m=&mailboxes[slot];\n for(;;){'
        replacement=' struct role_mailbox *m=&mailboxes[slot];\n for(;;){'
        # Roles now enter from the actual M4 mailbox, not a fixed AP assignment.
        role_poll='  }else if(m->role==ROLE_CPU){\n   if(slot==1||mos_strata_role_phase_stopped())mos_core_role_worker_poll();\n   else if(slot==2||slot==3){if(mos_strata_role_worker_poll(slot-2)<0)role_runtime_fault();}\n   else role_runtime_fault();\n  }else asm volatile("sti; hlt":::"memory");'
        old='  }else asm volatile("sti; hlt":::"memory");'
        assert s.count(old)==1;s=s.replace(old,role_poll)
        assert s.count(needle)==1;s=s.replace(needle,replacement)
        runtime.write_text(s)
    s=runtime.read_text()
    if 'mos_role_move_current' not in s:
        a=s.index('void role_step_boundary(void)\n{');b=s.index('\n}',a)+2
        body='extern const void *mos_role_move_current(void);\nvoid role_step_boundary(void)\n{\n static u64 boundary;u64 move[3],free_before=mos_role_memory_free_bytes();boundary++;\n unsigned cpu=1+(boundary-1)%(role_cpus-1);\n if(mos_role_move_begin(move)||role_reconfigure(cpu,ROLE_CPU,boundary))role_runtime_fault();\n const void *plan=mos_role_move_current();\n if(!plan||mos_core_role_moves_post(boundary+1,&plan,1))role_runtime_fault();\n int ret;do{ret=mos_core_role_disk_poll();if(!ret)role_pause();}while(!ret);\n if(ret!=1||mos_role_move_finish()||role_reconfigure(cpu,ROLE_IDLE,boundary)||mos_role_memory_free_bytes()!=free_before)role_runtime_fault();\n role_puts("ROLE_OBJECT_MOVE_PASS bytes=137 freed=1 cpu_op=1 runtime_step=1 shared_object_memory=1\\n");\n}'
        runtime.write_text(s[:a]+body+s[b:])
    make=source/'init/modelos_role/Makefile';s=make.read_text()
    if 'role-expert.o' not in s:make.write_text(s+'\nobj-y += ple_kernel.o role-expert.o role-tier.o\n')
    if 'role-dispatch.o' not in s:make.write_text(make.read_text()+'\nobj-y += role-dispatch.o\n')
    (source/'init/modelos_role/role-dispatch.c').write_text('#include \"'+str(repo/'serve/core/strata-dispatch-role.c')+'\"\n')
    for name in ['strata-tier-data.h','strata-dispatch-data.h']:shutil.copyfile(root/name,source/'init/modelos_role'/name)
    shutil.copyfile(repo/'serve/core/role-expert.c',source/'init/modelos_role/role-expert.c')
    (source/'init/modelos_role/role-tier.c').write_text('#include "'+str(repo/'serve/core/strata-tier.c')+'"\n')


def link(env,target,root):
    subprocess.run(['ld.lld','-r','--gc-sections','-u','mos_strata_dispatch_create','-u','mos_strata_dispatch_cpu','-u','mos_strata_dispatch_run',
        '-u','mos_strata_dispatch_destroy','-u','mos_strata_dispatch_phase_rows',str(paths['offload_build']/'cpu-dispatch/dispatch.o'),
        str(paths['offload_build']/'cpu-production/production.o'),'-o',str(target/'ple_kernel.o')],env=env,check=True)


def build_runtime(repo,root,env):
    """Bounded overlay exposes the existing M4 Move; no second memory owner."""
    source=root/'runtime-source';source.mkdir(exist_ok=True)
    text=(repo/'kernel/role/runtime.rs').read_text()
    text+='\n#[no_mangle]\npub unsafe extern "C" fn mos_role_move_current() -> *const Move {\n    (*core::ptr::addr_of!(DEMO)).as_ref().map_or(core::ptr::null(), |plan| plan as *const Move)\n}\n'
    (source/'runtime.rs').write_text(text)
    manifest=(repo/'kernel/role/Cargo.toml').read_text().replace('../../serve/core',str(repo/'serve/core'))
    (source/'Cargo.toml').write_text(manifest)
    out=root/'role-runtime';out.mkdir(exist_ok=True)
    subprocess.run(['cargo','build','--release','--target=x86_64-unknown-none','-Zbuild-std=core',
                    '--manifest-path',str(source/'Cargo.toml')],env=env,check=True)
    roots=['mos_role_enable_fpu','mos_role_memory_add_ram','mos_role_memory_import','mos_role_memory_free_bytes',
           'mos_role_move_begin','mos_role_move_finish','mos_role_move_current']
    subprocess.run(['ld.lld','-r','--gc-sections',*sum((['-u',n] for n in roots),[]),
                    str(root/'rust/x86_64-unknown-none/release/libmodelos_role_runtime.a'),'-o',str(out/'role-runtime.o')],env=env,check=True)
