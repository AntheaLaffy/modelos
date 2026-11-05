#!/usr/bin/env python3
"""Opt-in cache-flag diagnostic on a private payload copy; never changes kernels.

Patch every retained payload occurrence of named QMD fields, including initial
restore, per-publication writes and inline-QMD command data. Keep all dependency,
latch, semaphore, membar, code, constant and geometry bytes unchanged. The original
image and oracle stay immutable. Token gates decide whether a candidate qualifies.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
p=argparse.ArgumentParser()
p.add_argument('original',type=Path);p.add_argument('output',type=Path)
p.add_argument('--census',type=Path,required=True)
p.add_argument('--mode',choices=['original','metadata','data','all'],required=True)
a=p.parse_args();root=a.output.resolve();original=a.original.resolve()
assert root.is_relative_to('/workspaces/gpu') and root!=original
assert (original/'binding.json').is_file()
mode_masks={'original':0,'metadata':3,'data':12,'all':15}
mask=mode_masks[a.mode]
if not root.exists():
    root.mkdir(parents=True)
    for name in ['binding.json','family.json','state.json','state-data.h']:
        shutil.copyfile(original/name,root/name)
    for name in ['capture','bzImage']:
        (root/name).symlink_to((original/name).resolve())
    shutil.copyfile(original/'memory.bin',root/'memory.bin')
else:
    assert (root/'state-data.h').read_bytes()==(original/'state-data.h').read_bytes(), 'Existing output header differs'
    if not (root/'patch-map.json').exists():
        with (root/'memory.bin').open('rb')as f:
            assert hashlib.file_digest(f,'sha256').hexdigest()==json.loads((original/'binding.json').read_text())['memory_sha256'], 'Unmapped output payload differs'
header=(root/'state-data.h').read_text()
def array(name):
    body=header.split(' '+name+'[]={',1)[1].split('};',1)[0]
    return [list(map(int,re.sub(r'ULL|U','',line).strip('{},').split(',')))for line in body.splitlines()if line.startswith('{')]
mappings=array('state_mappings')
chunks=array('state_chunks')+array('state_stream_chunks')
if not (root/'patch-map.json').exists():
    sites=set()
    census=json.loads(a.census.read_text())
    for program in census['programs']:
        if program['batch']not in(1,16):continue
        assert not program['unresolved']
        sites.update(program['descriptor_sites']);sites.update(program['inline_payload_sites'])
    positions=set();missing=[]
    for address in sorted(sites):
        m=next(m for m in mappings if m[1]<=address+59<m[1]+m[2])
        allocation,va,_,offset=m;target=offset+address+59-va
        found=[source+target-dest for alloc,dest,source,size in chunks if alloc==allocation and dest<=target<dest+size]
        positions.update(found)
        if not found:missing.append(hex(address))
    assert not missing,('No payload coverage',missing)
    values=[];skipped=0
    with (root/'memory.bin').open('rb')as f:
        for position in sorted(positions):
            f.seek(position-1);version,value=f.read(2)
            if version>>4!=5:
                skipped+=1
                continue  # An earlier reset version can predate the QMD upload.
            values.append(dict(offset=position,original=value))
    assert values
    (root/'patch-map.json').write_text(json.dumps(dict(original=str(original),sites=len(sites),skipped_non_QMD_versions=skipped,values=values),indent=2)+'\n')
patch=json.loads((root/'patch-map.json').read_text());assert patch['original']==str(original)
with (root/'memory.bin').open('r+b')as f:
    for item in patch['values']:
        f.seek(item['offset']);f.write(bytes([item['original']&~mask]))
    f.flush()
binding=json.loads((original/'binding.json').read_text());binding['snapshot']=str(root)
# This diagnostic retains the frozen CPU executable and its original Image ID.
# It cannot be promoted as a deployable Image; a winner must be rebuilt normally.
with (root/'memory.bin').open('rb')as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
binding['memory_sha256']=digest
binding['gpu_diagnostic']=dict(mode=a.mode,clear_QMD_bits=[472+i for i in range(4)if mask&(1<<i)],source_image=str(original),payload_occurrences=len(patch['values']),requires_normal_rebuild_before_promotion=True)
(root/'binding.json').write_text(json.dumps(binding,indent=2)+'\n')
(root/'active-patch.json').write_text(json.dumps(binding['gpu_diagnostic'],indent=2)+'\n')
print('GPU_QMD_PATCH',json.dumps(binding['gpu_diagnostic']),flush=True)
