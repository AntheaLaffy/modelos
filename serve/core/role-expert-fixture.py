#!/usr/bin/env python3
"""Native fixed-role production expert phases; bounded component, no GPU model."""
import json,re,shutil,struct,subprocess,zlib
from pathlib import Path


def prepare(repo,root,base,run):
    code=repo/'serve/core';out=Path('/workspaces/build/core-strata/m5-role-expert-fixture');out.mkdir(exist_ok=True)
    subprocess.run(['python3',str(code/'strata-dispatch-build.py')],check=True)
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
            'if(!expert_args){ret=-22;goto out;}\n ret=mos_core_role_disk_cpu_post(1,transfers,image.segments,1,expert_args,0,1);')
        s=s.replace(' struct mos_strata_io_stats stats;',
            ' ret=mos_core_role_expert_check();if(ret)goto out;\n role_puts("ROLE_STEP_CPU_EXPERT production_rows=source_exact fixed_workers=2 fpu=left_on\\n");\n struct mos_strata_io_stats stats;')
        assert 'mos_core_role_expert_bind(role_va(s->physical)' in s;image.write_text(s)
    runtime=source/'init/modelos_role/runtime.c';s=runtime.read_text()
    if 'mos_strata_role_worker_poll' not in s:
        s='#include "role-step.h"\n#include "strata-role.h"\n'+s
        needle=' struct role_mailbox *m=&mailboxes[slot];\n for(;;){'
        replacement=''' struct role_mailbox *m=&mailboxes[slot];
 m->role=ROLE_CPU;
 if(slot==1){while(!mos_core_role_worker_poll())role_pause();}
 else if(slot==2||slot==3){while(!mos_strata_role_phase_stopped()){
  if(mos_strata_role_worker_poll(slot-2)<0)role_runtime_fault();role_pause();
 }}
 m->role=ROLE_IDLE;
 for(;;){'''
        assert s.count(needle)==1;s=s.replace(needle,replacement);runtime.write_text(s)
    make=source/'init/modelos_role/Makefile';s=make.read_text()
    if 'role-expert.o' not in s:make.write_text(s+'\nobj-y += ple_kernel.o role-expert.o role-tier.o\n')
    for name in ['strata-tier-data.h','strata-dispatch-data.h']:shutil.copyfile(root/name,source/'init/modelos_role'/name)
    shutil.copyfile(repo/'serve/core/role-expert.c',source/'init/modelos_role/role-expert.c')
    (source/'init/modelos_role/role-tier.c').write_text('#include "'+str(repo/'serve/core/strata-tier.c')+'"\n')


def link(env,target,root):
    subprocess.run(['ld.lld','-r','--gc-sections','-u','mos_strata_dispatch_create','-u','mos_strata_dispatch_cpu',
        '-u','mos_strata_dispatch_destroy','/workspaces/build/core-strata/cpu-dispatch/dispatch.o',
        '/workspaces/build/core-strata/cpu-production/production.o','-o',str(target/'ple_kernel.o')],env=env,check=True)
