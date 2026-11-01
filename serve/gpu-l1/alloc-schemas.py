#!/usr/bin/env python3
"""Derive implicit alloc parameter sizes from the pinned RM resource registry.

The class set was observed on this 5090/615.78.08 reference. An unrecognized
class is a coverage gap, never an excuse to guess the size behind a pointer.
"""
from pathlib import Path
import re
import sys

nv=Path(sys.argv[1])
output=Path(sys.argv[2])
classes={0x41,0xcb33,0x80,0x2080,0x2081,0xc661,0xde,0x90f1,0x50a0,
         0x40,0xa06c,0x9067,0x3e,0xc96f,0xcec0,0xcab5,0x79,0x83de}
sdk=nv/'src/common/sdk/nvidia/inc'
definitions={}
for p in [*(sdk/'class').glob('*.h'),sdk/'nvos.h']:
    for name,value in re.findall(r'^#define\s+(\w+)\s+\(?(0x[0-9a-fA-F]+)[UuLl]*\)?',p.read_text(),re.M):
        definitions[name]=(int(value,16),p.relative_to(sdk))
text=(nv/'src/nvidia/src/kernel/rmapi/resource_list.h').read_text()
text=re.sub(r'/\*.*?\*/|//[^\n]*','',text,flags=re.S)
entries={}
for match in re.finditer(r'\bRS_ENTRY\(',text):
    start=match.end();depth=1;args=[];field=start
    for i in range(start,len(text)):
        c=text[i]
        if c=='(':depth+=1
        elif c==')':
            depth-=1
            if not depth:
                args.append(text[field:i].strip());break
        elif c==',' and depth==1:
            args.append(text[field:i].strip());field=i+1
    if len(args)!=8 or args[0] not in definitions:
        continue
    cls,header=definitions[args[0]]
    if cls in classes:
        required=re.fullmatch(r'RS_(?:REQUIRED|OPTIONAL)\(([^)]+)\)',args[4])
        entries[cls]=(header,required[1].strip() if required else None)
missing=classes-entries.keys()
if missing:
    raise RuntimeError(f'Class registry entries missing: {missing}')
lines=['/* Generated from the pinned NVIDIA SDK and RM resource_list.h. */',
       '#include "alloc/alloc_channel.h"','#include "class/cl0005.h"',
       '#include "class/clb0b5sw.h"']
lines += [f'#include "{h}"' for h in sorted({str(h) for h,_ in entries.values()})]
lines += ['static size_t alloc_size(unsigned cls) {','switch(cls) {']
for cls,(_,name) in sorted(entries.items()):
    lines.append(f'case 0x{cls:x}: return '+(f'sizeof({name})' if name else '0')+';')
lines += ['default: return 0;','}','}']
output.write_text('\n'.join(lines)+'\n')
print('IMPLICIT_ALLOC_SCHEMAS',len(entries))
