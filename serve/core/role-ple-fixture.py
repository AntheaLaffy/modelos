#!/usr/bin/env python3
"""Bounded source-row fixture for native disk -> fixed CPU role conformance.

No arithmetic oracle is invented: the expected bytes are the source engine's
recorded PLE inputs, independently matched with the linked production decoder.
"""
import bisect,importlib.util,json,os,re,struct,subprocess,zlib
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.paths import paths


def prepare(repo, root, base, run):
    code=repo/'serve/core'; build=Path('/workspaces/build/core-strata')
    spec=importlib.util.spec_from_file_location('image_reader',code/'strata-image-reader.py')
    reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
    capture=json.loads((run/'capture/image.json').read_text())
    window=next(w for w in capture['windows'] if w['phase']==0 and w['info'][1]==1)
    info=window['info'];assert info[2:5]==[1,0,48]
    contexts=[c for c in capture['window_contexts'] if c['owner']==window['owner'] and c['info'][15]==info[5]]
    assert info[5]==0 or len(contexts)==1
    history=[-1,-1] if not contexts else [struct.unpack('<q',struct.pack('<Q',x))[0] for x in contexts[0]['info'][1:3]]
    subprocess.run(['python3',str(Path(__file__).resolve().parents[2]/'tools/offload/build_rows.py')],check=True)
    subprocess.run(['g++','-std=c++20','-O2','-no-pie','-I'+str(code),str(code/'strata-ple-control.cpp'),
                    str(paths['offload_build']/'cpu-ple/ple.o'),'-o',str(root/'ple-control')],check=True)
    with reader.ImageReader(run,window['checkpoint']) as image:
        expected=image.cpu(info[15],2560*4);tokens=image.cpu(info[16],4)
        (root/'ple-input.bin').write_bytes(struct.pack('<2i',*history)+tokens)
        subprocess.run([str(root/'ple-control'),'rows',str(root/'ple-input.bin'),str(root/'ple-rows.bin'),'1'],check=True)
        rows=struct.unpack('<16I',(root/'ple-rows.bin').read_bytes())
        # Use the admitted tier map and GGUF offset from the matching control.
        header=(build/'native-restore-highres/strata-ple-data.h').read_text()
        offset=int(re.search(r'#define STRATA_PLE_TABLE_OFFSET (\d+)ULL',header)[1])
        model=json.loads(Path('/workspaces/models/strata-resident/iq3_s/model-config.json').read_text())
        fid=next(int(k) for k,v in image.plan['files'].items() if v['path']=='/model/'+model['paths']['ple'])
        raw=b''.join(image.file_read(fid,offset+row*90,90) for row in rows)
    (root/'ple-raw.bin').write_bytes(raw)
    subprocess.run([str(root/'ple-control'),'decode',str(root/'ple-raw.bin'),str(root/'ple-decoded.bin'),'1'],check=True)
    assert (root/'ple-decoded.bin').read_bytes()==expected,'production decoder differs from source PLE bytes'
    payload=bytearray(512)
    payload[:36]=struct.pack('<8s7I',b'MOSPLE1\0',16,len(raw),len(expected),zlib.crc32(raw),zlib.crc32(expected),512,2048)
    payload+=raw;payload+=bytes(2048-len(payload));payload+=expected
    assert len(payload)==12288
    disk=bytearray((base/'init/modelos_role/image.raw').read_bytes())
    assert struct.unpack_from('<I',disk,12)[0]==2 and len(disk)%512==0
    struct.pack_into('<I',disk,12,3)
    struct.pack_into('<QQQII',disk,32+2*32,0xa000000,len(payload),len(disk)//512,zlib.crc32(payload),3)
    disk+=payload;struct.pack_into('<I',disk,24,0);struct.pack_into('<I',disk,24,zlib.crc32(disk[:512]))
    (root/'image.raw').write_bytes(disk)
    (root/'ple-fixture.json').write_text(json.dumps(dict(rows=rows,decoded_bytes=len(expected),
        source_window=window['checkpoint'],
        boundary='One real IQ4_NL PLE token, 16 rows; source-engine captured bytes, no model request/GPU/TCP performance'))+'\n')
    return root/'image.raw'


def patch(source, repo):
    image=source/'init/modelos_role/image.c';text=image.read_text()
    if 'ROLE_STEP_CPU_PLE' not in text:
        text='''extern u64 mos_core_role_ple_bind(const void *,u64);
extern int mos_core_role_ple_check(void);
static u64 ple_args;
'''+text
        text=text.replace('image.segments!=2','image.segments!=3')
        text=text.replace('  else{ret=-22;goto out;}\n }\n struct mos_core_disk_segment',
            '  else if(s->kind==3&&!ple_args)ple_args=mos_core_role_ple_bind(role_va(s->physical),s->bytes);\n  else{ret=-22;goto out;}\n }\n struct mos_core_disk_segment')
        # Declarations must follow role.h's u64 definition.
        text=text.replace('extern u64 mos_core_role_ple_bind(const void *,u64);\nextern int mos_core_role_ple_check(void);\nstatic u64 ple_args;\n','')
        text=text.replace('#include "image.h"','#include "image.h"\nextern u64 mos_core_role_ple_bind(const void *,u64);\nextern int mos_core_role_ple_check(void);\nstatic u64 ple_args;')
        text=text.replace('ret=mos_core_role_disk_post(1,transfers,image.segments);',
            'if(!ple_args){ret=-22;goto out;}\n ret=mos_core_role_disk_cpu_post(1,transfers,image.segments,1,ple_args,0,16);')
        text=text.replace(' struct mos_strata_io_stats stats;',
            ' ret=mos_core_role_ple_check();if(ret)goto out;\n role_puts("ROLE_STEP_CPU_PLE rows=16 bytes=10240 source_exact=pass fixed_core=1 fpu=left_on\\n");\n struct mos_strata_io_stats stats;')
        assert 'mos_core_role_ple_bind(role_va(s->physical)' in text
        image.write_text(text)
    runtime=source/'init/modelos_role/runtime.c';text=runtime.read_text()
    if 'mos_core_role_worker_poll' not in text:
        text='#include "role-step.h"\n'+text
        needle=' asm volatile("mov %0,%%cr3"::"r"(role_pa(role_pml4)):"memory");\n for(;;)asm volatile("sti; hlt":::"memory");'
        replacement=''' asm volatile("mov %0,%%cr3"::"r"(role_pa(role_pml4)):"memory");
 if(slot==1){
  if(mos_core_role_worker_init()){role_puts("ROLE_CPU_FPU_FAILED\\n");role_halt();}
  /* One bounded component graph in this fixture. Production workers keep
   * polling the same descriptor ring; no scheduling or per-Op FPU switch. */
  while(!mos_core_role_worker_poll())role_pause();
 }
 for(;;)asm volatile("sti; hlt":::"memory");'''
        if text.count(needle)==1:
            text=text.replace(needle,replacement)
        else:
            # The current M4 boot already enables the FPU once per core and
            # returns to a mailbox for later role changes. Keep that loop.
            needle=' struct role_mailbox *m=&mailboxes[slot];\n for(;;){'
            replacement=' struct role_mailbox *m=&mailboxes[slot];\n if(slot==1){\n  m->role=ROLE_CPU;\n  while(!mos_core_role_worker_poll())role_pause();\n  m->role=ROLE_IDLE;\n }\n for(;;){'
            assert text.count(needle)==1;text=text.replace(needle,replacement)
        runtime.write_text(text)
    make=source/'init/modelos_role/Makefile';text=make.read_text()
    if 'ple_kernel.o' not in text:make.write_text(text+'\nobj-y += ple_kernel.o role-ple.o\n')
    (source/'init/modelos_role/role-ple.c').write_text((repo/'serve/core/role-ple.c').read_text())
