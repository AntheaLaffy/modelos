"""Real-state component test; these timings are not an HTTP engine rate."""
import argparse
import json
import statistics
import time
from pathlib import Path

import torch
from safetensors import safe_open

from certified_head import CertifiedHead

p = argparse.ArgumentParser()
p.add_argument('--out', type=Path, required=True)
p.add_argument('--fixed', action='store_true')
p.add_argument('--bits', type=int, default=4)
p.add_argument('--counter-batch', type=int, choices=[1, 4, 16])
p.add_argument('--profile', action='store_true')
p.add_argument('--selected-backend', choices=['sddmm', 'gather'], default='sddmm')
p.add_argument('--selection', choices=['topk', 'tilemax'], default='topk')
a = p.parse_args()
assert a.counter_batch is None or a.fixed, 'row counters require a fixed graph'
torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
source = Path('/workspaces/engine/runs/sg-head-norm-probe-r1')


def vectors(x):
    if isinstance(x, list) and len(x) == 1024 and isinstance(x[0], (float, int)):
        return [x]
    return [row for child in x for row in vectors(child)]


rows = []
for i, block in enumerate(json.loads((source / 'head-hidden.json').read_text())):
    rows += vectors(block)[-(64 if i < 5 else 128):]
h = torch.tensor(rows, dtype=torch.bfloat16, device='cuda')
assert h.shape == (448, 1024)
oracle = json.loads((source / 'gate.json').read_text())
ids = torch.tensor([x for i in range(6) for x in oracle[f'1/{i}'][0]], device='cuda')
for path in Path('/workspaces/models/qwen3-0.6b/hf').glob('*.safetensors'):
    with safe_open(str(path), framework='pt', device='cpu') as f:
        if 'model.embed_tokens.weight' in f.keys():
            w = f.get_tensor('model.embed_tokens.weight').to('cuda')
            break

print('HEAD_COMPONENT_INIT', flush=True)
head = CertifiedHead(w, bits=a.bits, selected_backend=a.selected_backend, selection=a.selection)
print('HEAD_COMPONENT_READY', head.coarse_bytes, head.full_bytes, flush=True)
report = {'scope': '448 real B1 states regrouped; component only, not batched HTTP',
          'bits': a.bits, 'fixed_graph': a.fixed,
          'selected_backend': a.selected_backend,
          'selection': a.selection,
          'cache_policy': 'head-only warm component; HTTP must qualify any engine gain',
          'full_bf16_bytes': head.full_bytes, 'coarse_bytes': head.coarse_bytes, 'batches': []}
for batch in ([a.counter_batch] if a.counter_batch else (1, 4, 16)):
    expected = torch.cat([torch.nn.functional.linear(h[i:i+batch], w).argmax(-1)
                          for i in range(0, len(h), batch)])
    assert torch.equal(expected, ids), ('full head disagrees', batch)

    def candidate():
        result = []
        for i in range(0, len(h), batch):
            chunk = h[i:i+batch]
            chosen = head.predict_fixed(chunk) if a.fixed else head.predict(chunk)
            if chosen is None:
                chosen = torch.nn.functional.linear(chunk, w).argmax(-1)
            result.append(chosen)
        return torch.cat(result)

    # One complete warm pass covers dynamic candidate capacities before timing.
    actual = candidate()
    assert torch.equal(actual, expected), ('unsafe certificate', batch)
    head.reset_stats()
    if a.counter_batch:
        # Full body weights evict a compressed head between real decode steps.
        # Keep eviction outside profiler ranges; count every head/fallback node.
        eviction = torch.empty(512 * 1024 * 1024, dtype=torch.uint8, device='cuda')
        result = []
        row_details = []
        for i in range(0, len(h), batch):
            eviction.fill_(0)
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
            chunk = h[i:i+batch]
            chosen = head.predict_fixed(chunk) if a.fixed else head.predict(chunk)
            fell_back = chosen is None
            if chosen is None:
                chosen = torch.nn.functional.linear(chunk, w).argmax(-1)
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
            result.append(chosen)
            selected = head.last_selected.cpu() if a.fixed else None
            union = head.vocab if fell_back else torch.unique(selected).numel()
            row_details.append({'full_fallback': fell_back, 'unique_original_rows': union,
                                'original_row_fraction': union / head.vocab})
        assert torch.equal(torch.cat(result), expected)
        report['counter_calls'] = len(h) // batch
        report['stats'] = dict(head.stats)
        report['row_details'] = row_details
        report['mean_union_original_row_fraction'] = sum(r['original_row_fraction'] for r in row_details) / len(row_details)
        a.out.write_text(json.dumps(report, indent=2) + '\n')
        print('HEAD_COUNTER_DONE', json.dumps(report), flush=True)
        continue
    times = []
    for _ in range(3):
        torch.cuda.synchronize()
        start = time.perf_counter()
        actual = candidate()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000 / (len(h) // batch))
        assert torch.equal(actual, expected), ('unsafe timed certificate', batch)
    stats = dict(head.stats)
    full_times = []
    for _ in range(4):
        torch.cuda.synchronize()
        start = time.perf_counter()
        for i in range(0, len(h), batch):
            torch.nn.functional.linear(h[i:i+batch], w).argmax(-1)
        torch.cuda.synchronize()
        full_times.append((time.perf_counter() - start) * 1000 / (len(h) // batch))
    row = {'batch': batch, 'matches': len(h),
           'screen_ms_median': statistics.median(times), 'screen_repeats_ms': times,
           'full_ms_median': statistics.median(full_times[1:]), 'stats': stats,
           'mean_logical_weight_bytes': stats['logical_weight_read_bytes'] / stats['calls'],
           'mean_verified_row_fraction': stats['verified_rows'] / stats['sequences'] / len(w),
           'mean_bound_candidate_fraction': stats['possible_rows'] / stats['sequences'] / len(w)}
    report['batches'].append(row)
    a.out.write_text(json.dumps(report, indent=2) + '\n')
    print('HEAD_COMPONENT', json.dumps(row), flush=True)
    if a.profile:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                               torch.profiler.ProfilerActivity.CUDA]) as prof:
            actual = candidate()
            torch.cuda.synchronize()
        assert torch.equal(actual, expected)
        prof.export_chrome_trace(str(a.out.parent / f'head-b{batch}.trace.json.gz'))
