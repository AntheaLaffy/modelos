#!/usr/bin/env python3
"""Execute Mirage's actual Python dispatch, without inventing an SM100 port."""
import ast
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import urllib.error
import urllib.request

BASE = Path('/workspaces/megakernel')
OUT = Path('/workspaces/repository/docs/megakernel')
OUT.mkdir(parents=True, exist_ok=True)
refs = subprocess.check_output(['git', '-C', str(BASE / 'mirage'), 'ls-remote', '--heads', 'origin'], text=True)
(BASE / 'mirage-refs.txt').write_text(refs)

class Stub:
    num_dims = 2
    def __init__(self, *args, **kwargs):
        self.tasks = []
    def dim(self, _):
        return 1024
    def new_input(self, *args, **kwargs):
        pass
    def customized(self, *args, **kwargs):
        pass
    def register_task(self, *args, **kwargs):
        self.tasks.append(args[1])

def audit(line):
    revision, ref = line.split()
    url = f'https://raw.githubusercontent.com/mirage-project/mirage/{revision}/python/mirage/mpk/persistent_kernel.py'
    row = {'ref': ref, 'revision': revision, 'url': url}
    try:
        source = urllib.request.urlopen(url, timeout=45).read()
    except urllib.error.HTTPError as error:
        row['source_status'] = error.code
        return row
    except Exception as error:
        row['source_status'] = repr(error)
        return row
    row['source_sha256'] = hashlib.sha256(source).hexdigest()
    saved = BASE / 'mirage-branches' / f'{revision}.py'
    saved.parent.mkdir(exist_ok=True)
    saved.write_bytes(source)
    tree = ast.parse(source)
    row['sm120_literal_lines'] = [s.strip() for s in source.decode().splitlines()
                                 if 'sm_120' in s or 'compute_120' in s or '== 120' in s]
    row['dispatch_tests'] = []
    for cls in tree.body:
        if not isinstance(cls, ast.ClassDef) or cls.name != 'PersistentKernel':
            continue
        for method in cls.body:
            if not isinstance(method, ast.FunctionDef) or method.name not in ('linear_layer', 'linear_with_residual_layer'):
                continue
            module = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0), method], type_ignores=[])
            env = {'TBGraph': Stub, 'CyTBGraph': Stub}
            exec(compile(ast.fix_missing_locations(module), str(saved), 'exec'), env)
            for cc in (120, 100):
                for cutlass in (False, True):
                    owner = Stub()
                    owner.target_cc, owner.world_size, owner.mpi_rank = cc, 1, 0
                    owner.use_cutlass_kernel, owner.kn_graph = cutlass, Stub()
                    kwargs = {'self': owner, 'input': Stub(), 'weight': Stub(), 'output': Stub(),
                              'grid_dim': (16, 1, 1), 'block_dim': (128, 1, 1)}
                    if method.name == 'linear_with_residual_layer':
                        kwargs['residual'] = Stub()
                    test = {'method': method.name, 'target_cc': cc, 'use_cutlass_kernel': cutlass,
                            'boundary': 'actual source function with inert graph/tensor objects; no GPU execution'}
                    try:
                        env[method.name](**kwargs)
                        test['tasks'] = owner.kn_graph.tasks
                        test['status'] = 'returned'
                    except Exception as error:
                        test['status'] = type(error).__name__
                        test['error'] = str(error)
                    row['dispatch_tests'].append(test)
    return row

with ThreadPoolExecutor(max_workers=8) as pool:
    rows = list(pool.map(audit, refs.strip().splitlines()))
result = {'source': 'live remote branch tips, captured before tests', 'branches': rows}
(OUT / 'mirage-source-audit.json').write_text(json.dumps(result, indent=2) + '\n')
supported = [r['ref'] for r in rows if any(t['target_cc'] == 120 and t['status'] == 'returned'
                                         for t in r.get('dispatch_tests', []))]
print(json.dumps({'branches': len(rows), 'source_files': sum('source_sha256' in r for r in rows),
                  'dispatch_120_returned': supported}))

# Reproduce the upstream non-power-of-two reduction independently of CUDA.
def reduce_index(n, peak, padded=False):
    width = 1 << (n - 1).bit_length() if padded else n
    vals = [-1] * width
    vals[peak] = 1
    step = width // 2
    while step:
        old = vals.copy()
        for i in range(step):
            vals[i] = max(old[i], old[i + step])
        step //= 2
    return vals[0] == 1

reduction = []
for n in (256, 384, 512):
    missing = [i for i in range(n) if not reduce_index(n, i)]
    assert all(reduce_index(n, i, padded=True) for i in range(n))
    reduction.append({'block_threads': n, 'original_missing_peak_threads': missing,
                      'padded_reduction_all_peaks_pass': True})
(OUT / 'qwen-reduction-check.json').write_text(json.dumps(reduction, indent=2) + '\n')
print('REDUCTION_CHECK', [(r['block_threads'], len(r['original_missing_peak_threads'])) for r in reduction])
