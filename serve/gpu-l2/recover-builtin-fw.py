#!/usr/bin/env python3
"""Recover exact firmware bytes from this lane's cached Linux builtin objects.

Original objects are read only. Binaries remain outside Git; record provenance.
"""
import argparse,hashlib,json,os,subprocess
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--build',type=Path,required=True);p.add_argument('--directory',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True);a=p.parse_args()
digest=lambda b:hashlib.sha256(b).hexdigest();rows=[]
for name in ('gsp_ga10x.bin','ucodes_ga10x.bin','gsp_tu10x.bin','ucodes_tu10x.bin'):
 rel=Path('nvidia/615.78.08')/name
 obj=a.build/'drivers/base/firmware_loader/builtin'/rel.parent/(name+'.gen.o')
 symbols={q[2]:int(q[0],16) for line in subprocess.check_output(['nm','-n','--defined-only',str(obj)],text=True).splitlines() if len(q:=line.split())==3}
 starts=[v for k,v in symbols.items() if k.endswith('_bin_bin')]
 if starts!=[0] or '_fw_end' not in symbols:raise ValueError(f'unexpected builtin layout: {obj}')
 target=a.directory/rel;target.parent.mkdir(parents=True,exist_ok=True)
 temp=target.with_name(target.name+'.recover.tmp')
 if temp.exists():raise FileExistsError(temp)
 subprocess.run(['objcopy','-O','binary','--only-section=.rodata',str(obj),str(temp)],check=True)
 data=temp.read_bytes()
 if len(data)!=symbols['_fw_end']:raise ValueError(f'firmware size/symbol mismatch: {obj}')
 if target.exists():
  if target.read_bytes()!=data:raise ValueError(f'will not overwrite different firmware: {target}')
  temp.unlink()
 else:os.replace(temp,target)
 rows.append(dict(name=str(rel),bytes=len(data),sha256=digest(data),source_object=str(obj),source_object_sha256=digest(obj.read_bytes())))
a.manifest.parent.mkdir(parents=True,exist_ok=True);a.manifest.write_text(json.dumps(dict(files=rows,scope='Exact cached .rodata bytes bounded by builtin start/end symbols; source objects unchanged. Not an independent upstream-package hash verification.'),indent=2)+'\n')
print(json.dumps(rows,indent=2))
