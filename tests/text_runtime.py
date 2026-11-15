#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Census the production text staticlib's role services without a host libc.

The first run retains the requested 64 MiB boundary. A larger diagnostic run
only measures the full service path when that capacity aborts; it never counts
as a pass at 64 MiB. Original logs and the Image tokenizer extent are retained.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.paths import build_locks,paths
ROOT=Path(__file__).resolve().parents[1]
LINKER=paths['toolchain']/'usr/lib/llvm-19/bin/ld.lld'

def run(command,**kwargs):
    subprocess.run(list(map(str,command)),check=True,**kwargs)

def symbols(path,defined=False):
    out=subprocess.check_output(['nm','-g','--defined-only' if defined else '-u',str(path)],text=True,stderr=subprocess.DEVNULL)
    return {line.split()[-1] for line in out.splitlines() if len(line.split())>=2 and not line.endswith(':')}

def wrappers(names):
    lines=['.intel_syntax noprefix','.section .text']
    for i,name in enumerate(names):
        if name in ('abort','pause'):continue
        lines += [f'.global __wrap_{name}',f'__wrap_{name}:']
        registers=('rax','rcx','rdx','rsi','rdi','r8','r9','r10','r11')
        lines += ['push '+r for r in registers]
        lines += ['mov rsi,[rsp+32]','sub rsp,128']
        lines += [f'movdqu [rsp+{16*j}],xmm{j}' for j in range(8)]
        lines += [f'mov rdi,{i}','call census_call']
        lines += [f'movdqu xmm{j},[rsp+{16*j}]' for j in range(8)]
        lines += ['add rsp,128']+['pop '+r for r in reversed(registers)]
        lines += [f'jmp __real_{name}']
    lines += ['.section .note.GNU-stack,"",@progbits']
    return '\n'.join(lines)+'\n'

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--prepare-only',action='store_true')
    p.add_argument('--diagnostic-mib',type=int,default=512)
    a=p.parse_args();build=paths['build'];archive=build/'cargo/x86_64-unknown-linux-gnu/release/libmodelos_production_text.a'
    commands=dict(archive=str(archive),heap_mib=64,diagnostic_mib=a.diagnostic_mib,
                  source=['os/platform/support.rs','os/memory/heap.rs','tests/text_runtime.rs'],glibc=False,guest=False)
    if a.dry_run:print(json.dumps(commands,indent=2));return
    a.output.mkdir(parents=True,exist_ok=True)
    with build_locks(build):
        out=build/'tests/text-runtime';out.mkdir(parents=True,exist_ok=True)
        image=json.loads((build/'image.json').read_text());tokenizer=next(row for row in image['segments'] if row['kind']==1)
        offset=image.get('payload_offset',0)+tokenizer['sector']*512
        with Path(image['disk']).open('rb') as f:f.seek(offset);data=f.read(tokenizer['bytes'])
        if len(data)!=tokenizer['bytes'] or data!=Path(tokenizer['path']).read_bytes():raise ValueError('Image tokenizer extent differs from its declared source')
        token=a.output/'tokenizer.bin';token.write_bytes(data)
        commands['tokenizer']=dict(image=image['disk'],offset=offset,bytes=len(data),literal_source_equal=True)
        commands['source_commit']=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
        commands['source_status']=subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True)
        (out/'names.rs').write_text('const NAMES:&[&str]=&[];\n')
        env=dict(os.environ,MODELOS_CENSUS_OUT=str(out))
        compile=['rustc','--edition=2021','--crate-type=lib','--emit=obj','-Cpanic=abort','-Copt-level=2','-Crelocation-model=static',ROOT/'tests/text_runtime.rs','-o',out/'host.o']
        run(compile,env=env)
        run([LINKER,'-r','--whole-archive',archive,'--no-whole-archive','-o',out/'text.o'])
        imports=sorted(symbols(out/'text.o'))
        defined=symbols(out/'host.o',True)
        names=sorted((set(imports)&defined)|{'getrandom','abort','pause'})
        (a.output/'imports.json').write_text(json.dumps(dict(imports=imports,wrapped=names),indent=2)+'\n')
        (out/'names.rs').write_text('const NAMES:&[&str]=&'+json.dumps(names)+';\n')
        (out/'wrappers.S').write_text(wrappers(names))
        run(compile,env=env)
        run(['cc','-c',out/'wrappers.S','-o',out/'wrappers.o'])
        musl=build/'offload/cpu-production/musl'
        units=['string/'+n for n in ('memcpy','memset','memmove','memcmp','strlen','bcmp')]+['math/'+n for n in ('exp','log','exp_data','log_data','__math_oflow','__math_uflow','__math_xflow','__math_divzero','__math_invalid')]
        objects=[musl/('obj/src/'+n+'.o') for n in units]
        run(['make','-s','-C',musl,'-j4',*[str(p.relative_to(musl)) for p in objects]])
        sysroot=Path(subprocess.check_output(['rustc','--print','sysroot'],text=True).strip())/'lib/rustlib/x86_64-unknown-linux-gnu/lib'
        core=list(sysroot.glob('libcore-*.rlib'))+list(sysroot.glob('libcompiler_builtins-*.rlib'))
        link=[LINKER,'--gc-sections','--allow-multiple-definition','-T',ROOT/'tests/text_runtime.lds','-o',out/'census',out/'host.o',out/'wrappers.o',archive,*objects,*core]
        link += ['--wrap='+name for name in names]
        run(link)
        run(['readelf','-lWd',out/'census'],stdout=(a.output/'elf.txt').open('w'))
        if a.prepare_only:
            print("Prepared freestanding text census");return
        outputs=[]
        for mib in (64,a.diagnostic_mib):
            if outputs and outputs[-1]['returncode']==0:break
            begin=time.monotonic();log=a.output/f'heap-{mib}m.log'
            def bound():
                resource.setrlimit(resource.RLIMIT_AS,(1024**3,1024**3));resource.setrlimit(resource.RLIMIT_CORE,(0,0))
            with log.open('w') as f:r=subprocess.run([str(out/'census'),str(token),str(len(data)),str(mib*1024**2)],stdout=f,stderr=f,timeout=180,preexec_fn=bound)
            counts=Counter();fields={}
            with log.open() as f:
                for line in f:
                    key,_,value=line.strip().partition('=')
                    # std may write a partial stderr line between trace calls.
                    # Recover every raw event, including the OOM write calls.
                    for event in line.split('call=')[1:]:
                        counts[event.split()[0]]+=1
                    if key not in ('call','token') and 'call=' not in line:
                        fields[key]=value
            outputs.append(dict(heap_mib=mib,returncode=r.returncode,seconds=time.monotonic()-begin,services=dict(counts),fields=fields,log=str(log)))
        commands['runs']=outputs
        commands['boundary']='Host x86-64 freestanding ELF, actual role support and coalescing allocator; raw Linux loader I/O/TLS only, no libc or guest. 64 MiB capacity fixed. Larger run diagnostic only. Peak live usable payload excludes allocator headers, input mapping and TLS, all reported separately.'
        (a.output/'result.json').write_text(json.dumps(commands,indent=2)+'\n')
        print(json.dumps(outputs,indent=2))
if __name__=='__main__':main()
