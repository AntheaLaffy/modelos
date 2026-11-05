#!/usr/bin/env python3
"""Compile CPU Image inputs and initial placement; objects may move at runtime."""
import argparse
import hashlib
import json
import struct
import zlib
from pathlib import Path


def build(tokenizer,oracle,out):
    out.mkdir(parents=True,exist_ok=True)
    reference=json.loads(oracle.read_text())[0]
    assert reference['outputs']==len(reference['output_ids'])
    assert reference['input_length']==len(reference['input_ids'])
    assert 0<len(reference['input_ids'])<=2048 and 0<len(reference['output_ids'])<=2048
    asset=tokenizer.read_bytes()
    assert 0<len(asset)<16<<20
    fixture=struct.pack('<II',len(reference['input_ids']),len(reference['output_ids']))
    fixture+=struct.pack('<'+'I'*(len(reference['input_ids'])+len(reference['output_ids'])),*reference['input_ids'],*reference['output_ids'])
    payload=bytearray(512);segments=[]
    for kind,physical,data in [(1,0x8000000,asset),(2,0x9000000,fixture)]:
        sector=len(payload)//512
        segments.append(dict(kind=kind,physical=physical,bytes=len(data),sector=sector,crc32=zlib.crc32(data),sha256=hashlib.sha256(data).hexdigest()))
        payload+=data
        payload+=bytes(-len(payload)%512)
    arenas=[dict(kind=1,name='wasm_linear',physical=0x10000000,bytes=512<<20),dict(kind=2,name='wasm_table',physical=0x30000000,bytes=4<<20)]
    header=bytearray(struct.pack('<8s6I',b'MOSROLE1',1,len(segments),4,len(arenas),0,0))
    for s in segments:header+=struct.pack('<QQQII',s['physical'],s['bytes'],s['sector'],s['crc32'],s['kind'])
    header+=bytes((4-len(segments))*32)
    for a in arenas:header+=struct.pack('<QQII',a['physical'],a['bytes'],a['kind'],0)
    header+=bytes((4-len(arenas))*24+256)
    assert len(header)==512
    struct.pack_into('<I',header,24,zlib.crc32(header));payload[:512]=header
    (out/'image.raw').write_bytes(payload)
    manifest=dict(schema='modelos-role-cpu-v1',cpus=4,kernel_reserved=[0x1000000,0x8000000],segments=segments,arenas=arenas,
                  oracle_sha256=hashlib.sha256(oracle.read_bytes()).hexdigest(),engine='checked fixture, no model computation',
                  disk_bytes=len(payload),disk_sha256=hashlib.sha256(payload).hexdigest())
    (out/'image.json').write_text(json.dumps(manifest,indent=2)+'\n')
    # Remove only this compiler's superseded, formerly embedded build inputs.
    for name in ['image-layout.h','fixture.h','tokenizer-asset.o','.tokenizer-asset.o.cmd']:
        (out/name).unlink(missing_ok=True)
    return manifest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tokenizer',required=True,type=Path);p.add_argument('--oracle',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    a=p.parse_args();print(json.dumps(build(a.tokenizer,a.oracle,a.out),indent=2))

if __name__=='__main__':main()
