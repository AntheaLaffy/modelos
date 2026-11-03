"""Join normal CUPTI timing with separate NCU per-node DRAM counters."""
import argparse
import collections
import csv
import gzip
import io
import json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--timing', type=Path, required=True)
p.add_argument('--counters', type=Path, required=True)
p.add_argument('--http-result', type=Path, required=True)
p.add_argument('--out', type=Path, required=True)
a = p.parse_args()


def category(name):
    if 'gemm' in name.lower() or 'triton_tem_fused_mm' in name:
        return 'Head' if 'cutlass_80_wmma' in name else 'Body GEMMs'
    if '_fwd_grouped_kernel_stage1' in name or '_fwd_kernel_stage2' in name:
        return 'Attention'
    if 'norm' in name.lower() or 'rope' in name.lower():
        return 'Norm/RoPE'
    if 'act_and_mul' in name:
        return 'Activation'
    if 'store_kvcache' in name:
        return 'KV store'
    return 'Other GPU'


events = sorted((e for e in json.load(gzip.open(a.timing, 'rt'))['traceEvents']
                 if e.get('cat') == 'kernel'), key=lambda e: e['ts'])
graph = collections.Counter(e.get('args', {}).get('graph id', 0) for e in events).most_common(1)[0][0]
assert graph != 0
ge = [e for e in events if e['args'].get('graph id') == graph]
first = ge[0]['args']['graph node id']
groups, current = [], []
for e in ge:
    if e['args']['graph node id'] == first and current:
        groups.append(current)
        current = []
    current.append(e)
groups.append(current)
assert len(groups) == 127 and {len(g) for g in groups} == {312}
times, counts = collections.Counter(), collections.Counter()
for e in events:
    c = category(e['name'])
    times[c] += e['dur'] / len(groups) / 1000
    counts[c] += 1 / len(groups)
gap, overlap = 0.0, 0.0
for group in groups:
    end = group[0]['ts']
    union = 0.0
    for e in group:
        union += max(0, e['ts'] + e['dur'] - max(end, e['ts']))
        end = max(end, e['ts'] + e['dur'])
    span = end - group[0]['ts']
    gap += (span - union) / len(groups) / 1000
    overlap += (sum(e['dur'] for e in group) - union) / len(groups) / 1000

text = a.counters.read_text()
rows = csv.DictReader(io.StringIO(text[text.index('"ID",'):]))
kernels = {}
for row in rows:
    key = (row['Process ID'], row['ID'])
    item = kernels.setdefault(key, {'name': row['Kernel Name'], 'metrics': {}})
    value = row['Metric Value'].replace(',', '')
    item['metrics'][row['Metric Name']] = float(value)
traffic, writes, ncu_counts = collections.Counter(), collections.Counter(), collections.Counter()
for item in kernels.values():
    c = category(item['name'])
    metrics = item['metrics']
    traffic[c] += metrics['dram__bytes_op_read.sum'] / 1e9
    writes[c] += metrics['dram__bytes_op_write.sum'] / 1e9
    ncu_counts[c] += 1
assert dict(ncu_counts) == {c: round(v) for c, v in counts.items()}, (ncu_counts, counts)
http = json.loads(a.http_result.read_text())['rates'][0]
equivalent = http['batch'] / http['tok_s'] * 1000
core = sum(times.values()) + gap - overlap
table = [{'class': c, 'ms': times[c], 'read_GB': traffic[c], 'write_GB': writes[c],
          'kernels': ncu_counts[c]} for c in times]
report = {'timing_steps': len(groups), 'graph_nodes_per_step': 312,
          'counter_context_tokens': 193, 'table': table,
          'graph_gap_ms': gap, 'graph_overlap_ms': overlap,
          'gpu_active_plus_graph_gap_ms': core, 'http_equivalent_ms': equivalent,
          'boundary_difference_ms': equivalent - core,
          'total_read_GB': sum(traffic.values()),
          'read_floor_ms_at_1704_9_GBs': sum(traffic.values()) / 1704.9 * 1000,
          'limits': 'CUPTI averaged decode contexts129..255; counters at midpoint. HTTP-equivalent boundary difference includes prefill, occupancy, host work and harness differences; it is not an OS attribution. NCU durations are not normal latency.'}
a.out.write_text(json.dumps(report, indent=2) + '\n')
print('| Class | normal ms/decode | DRAM read GB |')
print('|---|---:|---:|')
for row in table:
    print(f"| {row['class']} | {row['ms']:.4f} | {row['read_GB']:.4f} |")
print(f'| Graph gap | {gap:.4f} | 0 |')
print(f'| Overlap adjustment | {-overlap:.4f} | 0 |')
print('ENGINE_ACCOUNTING', json.dumps({k:v for k,v in report.items() if k != 'table'}))
