#!/usr/bin/env python3
"""Keep byte-identical installed sources and verify their wheel/upstream identity."""
import base64
import csv
import hashlib
import json
from pathlib import Path
import shutil
import urllib.request

SITE=Path('/workspaces/venvs/perf-sglang/lib/python3.12/site-packages')
REPO=Path(__file__).resolve().parents[2]
COMMIT='297e54fd105e974cdf401e5b4d20253a22c16f90'
FILES=[
 'sglang/kernels/ops/attention/decode_attention.py',
 'sglang/kernels/ops/attention/extend_attention.py',
 'sglang/kernels/ops/attention/metadata.py',
 'sglang/kernels/ops/attention/score_mod.py',
 'sglang/kernels/jit/csrc/elementwise/rmsnorm.cuh',
 'sglang/kernels/jit/csrc/elementwise/fused_add_rmsnorm.cuh',
 'sglang/kernels/jit/csrc/elementwise/qknorm.cuh',
 'sglang/kernels/jit/csrc/elementwise/rope.cuh',
 'sglang/kernels/jit/csrc/elementwise/activation.cuh',
 'sglang/kernels/jit/csrc/elementwise/kvcache.cuh',
 'sglang/kernels/jit/include/sgl_kernel/impl/norm.cuh',
 'sglang/kernels/jit/include/sgl_kernel/runtime.cuh',
 'sglang/srt/layers/sampler.py',
 'sglang/srt/layers/linear.py',
 'sglang/srt/layers/quantization/unquant.py',
]

def main():
    records={row[0]:row[1] for row in csv.reader((SITE/'sglang-0.5.23.dist-info/RECORD').open())}
    destination=REPO/'serve/kernels/upstream'
    destination.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(SITE/'sglang-0.5.23.dist-info/licenses/LICENSE',destination/'LICENSE.sglang')
    rows=[]
    for name in FILES:
        p=SITE/name
        if not p.exists():
            print('SOURCE_NOT_FOUND',name,flush=True)
            continue
        data=p.read_bytes()
        digest=hashlib.sha256(data).hexdigest()
        wheel='sha256='+base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip('=')
        upstream_path='python/'+name
        url=f'https://raw.githubusercontent.com/sgl-project/sglang/{COMMIT}/{upstream_path}'
        try:
            with urllib.request.urlopen(url,timeout=60) as response:
                remote=response.read()
            match=data==remote
            upstream_sha256=hashlib.sha256(remote).hexdigest()
            error=None
        except Exception as exc:
            match=None;upstream_sha256=None;error=repr(exc)
        target=destination/name
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(data)
        rows.append({'installed_path':str(p),'copied_path':str(target.relative_to(REPO)),
            'sha256':digest,'wheel_record_equal':records.get(name)==wheel,
            'upstream_commit':COMMIT if match else 'unknown','candidate_commit':COMMIT,
            'upstream_path':upstream_path,'upstream_url':url,'upstream_equal':match,
            'upstream_sha256':upstream_sha256,'fetch_error':error,'patch':'none',
            'license':'Apache-2.0 (package license; existing per-file notices preserved)'})
        print('SOURCE_VERIFIED',name,rows[-1]['wheel_record_equal'],match,flush=True)
    out=REPO/'docs/kernels'
    out.mkdir(parents=True,exist_ok=True)
    (out/'sources.json').write_text(json.dumps(rows,indent=2)+'\n')
    lines=['# Kernel provenance', '',
        'Source identity is verified independently of execution. Binary and launch evidence is recorded in `inventory.json` after capture.', '',
        'Installed prefix: `/workspaces/venvs/perf-sglang/lib/python3.12/site-packages/`. Upstream repository: [sgl-project/sglang](https://github.com/sgl-project/sglang).', '',
        '| Installed path / copied source | Upstream commit | SHA256 | License / patch |',
        '| --- | --- | --- | --- |']
    for row in rows:
        name=str(Path(row['installed_path']).relative_to(SITE))
        lines.append(f"| [{name}](../../{row['copied_path']}) | `{row['upstream_commit']}` | `{row['sha256']}` | Apache-2.0; original notices retained; no patch |")
    lines += ['', 'Full upstream paths, fetch results and wheel RECORD verification are in [sources.json](sources.json).', '',
        'The copied SGLang package license is [LICENSE.sglang](../../serve/kernels/upstream/LICENSE.sglang). Files without an individual header retain their original bytes and the package license.', '',
        'NVIDIA cuBLAS/cuBLASLt binaries are proprietary CUDA components, not Apache-2.0 SGLang source. PyTorch and FlashInfer-generated kernels retain their separate upstream license identities. Their executed modules must be matched by hash before native use or redistribution.']
    (out/'PROVENANCE.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':
    main()
