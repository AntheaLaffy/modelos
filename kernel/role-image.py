#!/usr/bin/env python3
"""Compile the bounded CPU fixture Image layout, without QEMU loader devices."""
import argparse
import hashlib
import json
from pathlib import Path

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--tokenizer',required=True,type=Path);p.add_argument('--oracle',required=True,type=Path)
p.add_argument('--out',required=True,type=Path)
a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
reference=json.loads(a.oracle.read_text())[0]
assert reference['outputs']==len(reference['output_ids'])
assert reference['input_length']==len(reference['input_ids'])
asset=a.tokenizer.resolve();size=asset.stat().st_size
assert 0<size<16<<20
(a.out/'image-layout.h').write_text('''/* Generated Image layout. */
#define ROLE_TOKENIZER_PHYS 0x08000000UL
#define ROLE_TOKENIZER_BYTES %dUL
#define ROLE_LINEAR_PHYS 0x10000000UL
#define ROLE_TABLE_PHYS 0x30000000UL
#define ROLE_TOKENIZER_ASSET_PATH %s
'''%(size,json.dumps(str(asset))))
(a.out/'fixture.h').write_text('/* Generated from existing qualified oracle; no model computation. */\n'+''.join('static const u32 role_fixture_'+name+'[]={'+','.join(map(str,reference[key]))+'};\n'for name,key in [('input','input_ids'),('output','output_ids')]))
manifest=dict(schema='modelos-role-cpu-v1',cpus=4,kernel_reserved=[0x1000000,0x8000000],
              tokenizer=dict(physical=0x8000000,bytes=size,sha256=hashlib.sha256(asset.read_bytes()).hexdigest()),
              arenas=[dict(name='wasm_linear',physical=0x10000000,bytes=512<<20),dict(name='wasm_table',physical=0x30000000,bytes=4<<20)],
              oracle_sha256=hashlib.sha256(a.oracle.read_bytes()).hexdigest(),engine='checked fixture, no model computation')
(a.out/'image.json').write_text(json.dumps(manifest,indent=2)+'\n')
