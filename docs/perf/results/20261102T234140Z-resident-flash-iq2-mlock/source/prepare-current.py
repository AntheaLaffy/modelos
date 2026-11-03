#!/usr/bin/env python3
"""Freeze the accepted current L1 image; never rebuild or edit the L1 lane."""
import hashlib
import json
from pathlib import Path
import shutil

repo=Path('/workspaces/repository');base=Path('/tmp/modelos-perf/native-current')
evidence=repo/'docs/perf/results/native-current-inputs'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
if base.exists():
    frozen=json.loads((base/'source.json').read_text())
    assert sha(base/'bzImage')==frozen['image_sha256']
    for name,asset in frozen['assets'].items():
        p=Path(name) if Path(name).name=='qwen3-bf16.bin' else base/Path(name).name
        assert sha(p)==asset['sha256']
    print('Reusing verified frozen native image',frozen['image_sha256'])
    raise SystemExit(0)
base.mkdir(parents=True);evidence.mkdir(exist_ok=True)
origin=repo/'docs/gpu-serve/l1-throughput-tcp-qualified-public-base-result.json'
result=json.loads(origin.read_text())
assert result['pass'] and result['tcp_pass'] and result['after']==result['before'] and not result['needs_host_reboot']
image=Path(result['command'][result['command'].index('-kernel')+1]);build=image.parents[3]
assert sha(image)==result['image_sha256']
shutil.copyfile(image,base/'bzImage');assert sha(base/'bzImage')==result['image_sha256']
template=json.loads(origin.read_text());assets={}
for i,arg in enumerate(template['command']):
    if not arg.startswith('loader,file='):continue
    filename=Path(arg.split('file=',1)[1].split(',',1)[0])
    assets[str(filename)]={'sha256':sha(filename),'bytes':filename.stat().st_size}
    if filename.name!='qwen3-bf16.bin':
        target=base/filename.name;shutil.copyfile(filename,target)
        template['command'][i]=arg.replace(str(filename),str(target))
for relative,expected in result['build_metadata']['files'].items():
    p=build/relative
    if relative=='.config' or relative.startswith('headers/') or relative=='source.patch':
        assert sha(p)==expected,(relative,'accepted input changed')
        target=evidence/relative.lstrip('.');target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(p,target)
shutil.copyfile(origin,evidence/'upstream-result.json')
receipt={'accepted_result_sha256':sha(origin),'image_sha256':result['image_sha256'],
    'build_metadata':result['build_metadata'],'assets':assets,
    'boundary':'Exact accepted current L1 graph TCP image copied without code or configuration changes; original lane files preserved. Existing native accounting is used.'}
for p,d in [(base/'source.json',receipt),(evidence/'source.json',receipt),(base/'template.json',template)]:
    p.write_text(json.dumps(d,indent=2)+'\n')
print(json.dumps(receipt,indent=2))
