# SPDX-License-Identifier: MIT
"""Compile a requested source's canonical translation unit without writing objects."""
from contextlib import ExitStack
import fcntl
import os
from pathlib import Path
import shlex
import subprocess
from tools.paths import paths


def translation_unit(source, build):
    source=Path(source).resolve(strict=True)
    build=Path(build).resolve(strict=True)
    candidates=[]
    for receipt in (build/'init/modelos_role').rglob('.*.cmd'):
        lines=receipt.read_text().splitlines()
        commands=[line.split(':=',1)[1].strip() for line in lines
                  if line.startswith(('savedcmd_','cmd_')) and ':=' in line]
        units=[line.split(':=',1)[1].strip() for line in lines
               if line.startswith('source_') and ':=' in line]
        if len(commands)!=1 or len(units)!=1:
            continue
        unit=Path(units[0])
        if not unit.is_absolute():
            unit=build/unit
        direct=unit.resolve()==source
        dependency=False
        if not direct:
            for line in lines:
                name=line.strip().removesuffix('\\').strip()
                if not name or name.startswith(('#','$')) or ':=' in name:
                    continue
                path=Path(name)
                if not path.is_absolute():
                    path=build/path
                if path.resolve()==source:
                    dependency=True
                    break
        if direct or dependency:
            candidates.append((not direct,receipt,unit.resolve(),shlex.split(commands[0])))
    if not candidates:
        raise ValueError('No saved canonical translation unit contains '+str(source)+
                         '; run the normal build after adding or moving a source')
    score=min(row[0] for row in candidates)
    candidates=[row for row in candidates if row[0]==score]
    if len(candidates)!=1:
        raise ValueError('Source belongs to several translation units; select the translation unit: '+
                         ', '.join(str(row[2]) for row in candidates))
    _,receipt,unit,original=candidates[0]
    args=[];skip=False
    for arg in original[1:]:
        if skip:
            skip=False
            continue
        if arg=='-o':
            skip=True
            continue
        if arg=='-c' or arg.startswith('-Wp,-MMD,') or arg in ('-flto=thin','-fsplit-lto-unit'):
            continue
        args.append(arg)
    return dict(source=str(source),translation_unit=str(unit),command_file=str(receipt),
                argv=[original[0],*args,'-fsyntax-only'])


def check_file(source, build, *, overlay=None):
    """Use existing Kbuild flags and retain its metadata while the compiler runs.

    The optional VFS overlay replaces generated fixture inputs, not the source
    tree. It is the same compiler port used by the full Image integration test.
    """
    build=Path(build).resolve(strict=True)
    with ExitStack() as resources:
        for name in (build.with_name(build.name+'.lock'),build/'.build.lock'):
            lease=resources.enter_context(name.open('a'))
            fcntl.flock(lease,fcntl.LOCK_SH)
        command=translation_unit(source,build)
        argv=list(command['argv'])
        if overlay is not None:
            argv+=['-ivfsoverlay',str(Path(overlay).resolve(strict=True))]
        env=dict(os.environ)
        toolchain=paths['toolchain']/'usr'
        env['PATH']=str(toolchain/'lib/llvm-19/bin')+':'+str(toolchain/'bin')+':'+env['PATH']
        subprocess.run(argv,cwd=build,env=env,check=True)
    return {key:value for key,value in command.items() if key!='argv'}
