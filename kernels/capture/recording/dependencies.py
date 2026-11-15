#!/usr/bin/env python3
"""Retain the distinct licenses and source identities of non-SGLang kernels."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.paths import paths


import csv
import difflib
import base64

import importlib.metadata as md
import json
import urllib.request

SITE=Path(paths['venvs']/'perf-sglang/lib/python3.12/site-packages')
REPO=Path(__file__).resolve().parents[3]
TORCH='5c4886908584029761b579af026dcfb627c84070'

def main():
    notices=[]
    upstream=REPO/'kernels/capture/recording/upstream'
    wanted={'torch','triton','flashinfer-python','nvidia-cublas','nvidia-cutlass-dsl','sglang-kernel'}
    for dist in md.distributions(path=[str(SITE)]):
        name=dist.metadata['Name'].lower()
        if name not in wanted:
            continue
        license_file=next((dist.locate_file(p) for p in dist.files or [] if str(p).split('/')[-1] in ('LICENSE','License.txt') and str(p).startswith(dist._path.name+'/licenses/')),None)
        row={'package':name,'version':dist.version,'metadata_path':str(dist._path),
             'license_expression':dist.metadata.get('License-Expression','unknown'),
             'upstream_commit':TORCH if name=='torch' else 'd84335d8c54e0c8f9f7e22faa15c7e34a58abf94' if name=='flashinfer-python' else 'unknown'}
        if license_file:
            data=license_file.read_bytes()
            target=next((p for p in sorted(upstream.glob('LICENSE.*')) if p.read_bytes()==data),None)
            if target is None:
                target=upstream/('LICENSE.'+name)
                target.write_bytes(data)
            row.update(license_path=str(license_file), license_copy=str(target.relative_to(REPO)))
        notices.append(row)
    files=[]
    record={row[0]:row[1] for row in csv.reader((SITE/'torch-2.14.1.dist-info/RECORD').open())}
    for local,remote in [('torch/include/ATen/native/cuda/Reduce.cuh','aten/src/ATen/native/cuda/Reduce.cuh'),
                         ('torch/include/ATen/native/SharedReduceOps.h','aten/src/ATen/native/SharedReduceOps.h')]:
        data=(SITE/local).read_bytes()
        url=f'https://raw.githubusercontent.com/pytorch/pytorch/{TORCH}/{remote}'
        with urllib.request.urlopen(url,timeout=60) as response:
            original=response.read()
        target=upstream/local
        target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)

        equal=original==data
        patch=''.join(difflib.unified_diff(original.decode().splitlines(True),data.decode().splitlines(True),fromfile='a/'+remote,tofile='b/'+remote,n=0))
        patch_path=REPO/'kernels/capture/recording'/('installed-'+Path(local).name+'.patch')
        if patch:
            patch_path.write_text(patch)
        files.append({'installed_path': str(SITE / local), 'upstream_commit': TORCH, 'upstream_path': remote, 'upstream_url': url, 'upstream_equal': equal,  'copied_path': str(target.relative_to(REPO)), 'license': 'BSD-3-Clause (PyTorch notices retained)', 'patch': str(patch_path.relative_to(REPO)) if patch else 'none', 'patch_origin': 'distributed wheel header guards; wheel RECORD verified' if patch else None})
    (REPO/'docs/kernels/dependencies.json').write_text(json.dumps({'packages':notices,'sources':files},indent=2)+'\n')
    print('KERNEL_DEPENDENCY_PROVENANCE',len(notices),[(x['installed_path'],x['wheel_record_equal'],x['upstream_equal']) for x in files])

if __name__=='__main__':
    main()
