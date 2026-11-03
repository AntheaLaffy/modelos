#!/usr/bin/env python3
"""Render measured resident-bank results; no invented missing cells."""
import argparse
import json
from pathlib import Path
import statistics

parser = argparse.ArgumentParser()
parser.add_argument('--normal', type=Path, required=True)
parser.add_argument('--profile', type=Path, required=True)
parser.add_argument('--reference', type=Path)
parser.add_argument('--q2', type=Path)
parser.add_argument('--candidate', type=Path, help='Separate quality-only candidate; not a residency result')
args = parser.parse_args()
repo = Path(__file__).resolve().parents[2]
out = repo / 'docs/perf/resident-matrix.md'


def load(path):
    return json.loads(path.read_text())


def quantile(values, q):
    values = sorted(values)
    position = (len(values) - 1) * q
    index = int(position)
    return values[index] + (values[min(index + 1, len(values) - 1)] - values[index]) * (position - index)


def link(run, name):
    return f'[raw](results/{run.name}/{name})'


def table(run):
    manifest = load(run / 'manifest.json')
    lines = [f'**g485 / modelos-vfio / RTX 5090; {manifest["date_utc"]} UTC; '
             f'llama.cpp b12032; {manifest["precision"]}; 32768-MiB RAM guest.**', '',
             '| Input/output | Concurrency | Guest cache | Output tok/s, whole cohort | Prompt tok/s, whole cohort | TTFT P50/P99 ms | Native per-sequence decode-gap tok/s, median | Disk MB | Disk busy s | RSS peak GB | VRAM sampled peak GB | Evidence |',
             '|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    for path in sorted(run.glob('*-16-b*-*.json')):
        row = load(path)
        requests = row['records']
        assert all(r['final']['timings']['cache_n'] == 0 for r in requests)
        values = [r['ttft_seconds'] * 1000 for r in requests]
        decode = statistics.median(r['final']['timings']['predicted_per_second'] for r in requests)
        lines.append(f'| {row["shape"][0]}/16 | {row["batch"]} | {row["cache"]} | '
                     f'{row["output_tokens_per_second"]:.3f} | {row["prompt_tokens_per_second"]:.3f} | '
                     f'{quantile(values,.5):.3f}/{quantile(values,.99):.3f} | {decode:.3f} | '
                     f'{row["counters"]["guest_block_read_bytes"]/1e6:.3f} | '
                     f'{row["counters"]["guest_disk_busy_seconds"]:.3f} | '
                     f'{row["peak"]["rss_bytes"]/1e9:.3f} | '
                     f'{row["meter"]["vram_used_peak_bytes"]/1e9:.3f} | {link(run,path.name)} |')
    lines += ['', f'Exact command: {link(run,"server-command.json")}; machine/RAM/limits: '
              f'{link(run,"boundary.json")}; exit/device check: {link(run,"manifest.json")}.', '']
    return lines


lines = ['# Resident experts / rare-table disk baseline', '',
         'These are controlled no-KV-reuse requests (`cache_n=0`), including a '
         'new TCP connection, JSON/SSE and response drain. Warm repeats isolate '
         'weight/table caching; they are not the maximum same-prefix serving '
         'rate with native KV reuse enabled. Random token IDs are fixed by seed '
         'and shared within each cohort; quality uses separate public text.', '',
         'There is one synchronized cohort per cell (one or four requests). '
         'P99 is consequently near the maximum and does not establish a tail SLO. '
         'Native decode rate describes each sequence over generated-token gaps, '
         'not aggregate end-to-end throughput. GB/MB are decimal.', '']
lines += table(args.normal)
lines += ['## Request boundary and fault counters', '',
          '**Same machine, date, engine, precision, shape and concurrency as the normal matrix above.** '
          'Client timers are CPU work, not exclusive wall-time fractions. TTFT minus the native '
          'prompt timer also contains queueing/sampling/transport; it is not a pure TCP timer.', '',
          '| Input/output | C | Cache | Client JSON / SSE CPU us per request | Max TTFT minus native prompt ms | Minor / major faults | Physical QEMU CPU ms/output token |',
          '|---|---:|---|---:|---:|---:|---:|']
for path in sorted(args.normal.glob('*-16-b*-*.json')):
    row=load(path);rs=row['records'];n=len(rs)
    encode=sum(r['json_encode_cpu_ns'] for r in rs)/n/1000
    parse=sum(r['sse_parse_cpu_ns'] for r in rs)/n/1000
    residual=max(r['ttft_seconds']*1000-r['final']['timings']['prompt_ms'] for r in rs)
    faults=row['faults'];cpu=row.get('host_qemu_cpu_seconds_per_output_token')
    lines.append(f'| {row["shape"][0]}/16 | {row["batch"]} | {row["cache"]} | {encode:.3f}/{parse:.3f} | {residual:.3f} | {faults["minor_faults"]}/{faults["major_faults"]} | {cpu*1000:.3f} |')
lines += ['', 'Tokenization is outside this token-ID request boundary. Server-side allocator and '
          'network CPU not resolved by sampling remain unassigned; zero CUDA allocation API time '
          'does not prove zero host allocation. Fault counts cover server threads across the cohort.', '']
if args.q2:
    if any(args.q2.glob('*-16-b*-*.json')):
        lines += ['## All-resident low-bit trial', ''] + table(args.q2)
    else:
        lines += ['## All-resident low-bit trial', '',
                  f'No completed inference cell: {link(args.q2,"manifest.json")}, '
                  f'{link(args.q2,"server.log")}. Failure is not zero throughput.', '']
profile = args.profile / 'nsys-decomposition.json'
if profile.exists():
    data = load(profile)
    lines += ['## Same-path profiler observations', '',
              f'**g485 / modelos-vfio / RTX 5090; {data["date_utc"]} UTC; llama.cpp b12032; '
              'IQ2_XS mixed main / IQ4_NL table; shapes and concurrency below; profiled runs.**', '',
              '| Input/output | C | Cache | Window s | GPU kernel union ms | GPU copy union ms | Launch API union ms | Memcpy API while GPU inactive ms | Allocation API union ms | H2D/DtoH observed GB | GPU attribution qualified | All-GPU-kernel deletion ceiling | Named elementwise deletion ceiling |',
              '|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|']
    for row in data['cohorts']:
        durations = row['layer_observed_union_ns']
        copies = row['copies']
        qualified = row['device_attribution_qualified']
        ceiling = f'{row["all_kernel_deletion_ceiling"]:.4f}x' if qualified else 'unqualified'
        element = f'{row["elementwise_complete_deletion_ceiling"]:.4f}x' if qualified else 'unqualified'
        lines.append(f'| {row["shape"][0]}/16 | {row["batch"]} | {row["cache"]} | '
                     f'{row["client_window_ns"]/1e9:.3f} | {durations["kernel"]/1e6:.3f} | '
                     f'{durations["copy"]/1e6:.3f} | {durations["launch"]/1e6:.3f} | '
                     f'{row.get("copy_api_while_gpu_inactive_ns",0)/1e6:.3f} | '
                     f'{durations["allocation"]/1e6:.3f} | '
                     f'{copies.get("1",{}).get("bytes",0)/1e9:.3f}/'
                     f'{copies.get("2",{}).get("bytes",0)/1e9:.3f} | {qualified} | {ceiling} | {element} |')
    lines += ['', f'Clipped CUPTI/OSRT data and diagnostics: {link(args.profile,"nsys-decomposition.json")}. '
              'Overlapping intervals are not additive. Copy bytes are payloads of fully contained '
              'events; boundary events retain separate upper bounds. These are not all PCIe transactions. '
              'Deletion ceilings are optimistic upper bounds, not predicted speedups.', '']
cpu = args.profile / 'cpu-decomposition.json'
if cpu.exists():
    data = load(cpu)
    lines += ['## CPU sample attribution', '',
              f'**g485 / modelos-vfio; {data["date_utc"]} UTC; same profiled llama.cpp b12032 '
              'IQ2_XS requests, shapes/concurrency below.** Values are weighted CPU **core-seconds**, '
              'not a wall-time partition; sampling error and unresolved stacks remain explicit.', '',
              '| Input/output | C | Cache | CPU expert operator | OpenMP runtime/synchronization | CPU dot, operator unresolved | Kernel network | Allocation/fault | Other/unresolved and remaining classes |',
              '|---|---:|---|---:|---:|---:|---:|---:|---:|']
    keys = ['cpu_expert_operator','openmp_runtime_and_synchronization',
            'cpu_dot_arithmetic_operator_unresolved','kernel_network','allocation_or_page_fault']
    for row in data['cohorts']:
        values = row['sampled_cpu_seconds_by_category']
        fields = ' | '.join(f'{values.get(k,0):.3f}' for k in keys)
        other = sum(v for k,v in values.items() if k not in keys)
        lines.append(f'| {row["shape"][0]}/16 | {row["batch"]} | {row["cache"]} | {fields} | {other:.3f} |')
    lines += ['', f'Exact event filter, stacks and clipping rules: {link(args.profile,"cpu-decomposition.json")}. '
              'A zero category means no admitted sample, not proven zero work.', '']
if args.reference:
    lines += ['## Fixed public quality controls', '',
              '**g485 / modelos-vfio / RTX 5090; UTC dates are in the run identifiers below; llama.cpp b12032; '
              'batch 1; variable public prompts; eight greedy QA tokens / sixteen general tokens. '
              'Warm engine, mixed file-cache state; quality runs are not cold-cache performance points.**', '',
              '| Variant | Integer QA correct | Delta against BF16, percentage points | General sequences exactly equal /12 | General equal positions /192 |',
              '|---|---:|---:|---:|---:|']
    reference_qa = load(args.reference / 'quality.json')['records']
    reference_gen = load(args.reference / 'generation-quality.json')['records']
    assert len(reference_qa) == len(reference_gen) == 12
    assert all(len(r['result']['tokens']) == 16 for r in reference_gen)
    ref_score = sum(r['correct'] for r in reference_qa)
    quality_run = args.normal if (args.normal/'generation-quality.json').exists() else args.profile
    for run in [quality_run, args.candidate or args.q2]:
        if run is None or not (run/'generation-quality.json').exists():
            continue
        qa = load(run/'quality.json')['records']
        gen = load(run/'generation-quality.json')['records']
        assert len(qa) == len(gen) == 12
        assert all(len(r['result']['tokens']) == 16 for r in gen)
        assert all(a['input_ids'] == b['input_ids'] for a,b in zip(qa,reference_qa)), 'QA input mismatch'
        assert all(a['input_ids'] == b['input_ids'] for a,b in zip(gen,reference_gen)), 'General input mismatch'
        score = sum(r['correct'] for r in qa)
        same = sum(a['result']['tokens'] == b['result']['tokens'] for a,b in zip(gen,reference_gen))
        positions = sum(x == y for a,b in zip(gen,reference_gen) for x,y in zip(a['result']['tokens'],b['result']['tokens']))
        lines.append(f'| {run.name} | {score}/12 | {(score-ref_score)/12*100:+.1f} | {same}/12 | {positions}/192 |')
    lines += [f'| BF16 reference: {args.reference.name} | {ref_score}/12 | 0.0 | 12/12 | 192/192 |', '',
              f'Reference outputs: {link(args.reference,"quality.json")}, {link(args.reference,"generation-quality.json")}. '
              'These twelve easy QA items do not establish general quality parity. '
              'Free-generation equality measures perturbation; contexts differ after the first divergence. '
              'The mixed candidate quality-only run keeps its PLE table disk-backed; '
              'it is not evidence that the all-resident configuration fits. '
              'BF16 is a disk-streamed correctness reference, not a matched throughput baseline.', '']
else:
    lines += ['BF16 quality comparison is **pending**, not inferred from model-card scores.', '']
out.write_text('\n'.join(lines) + '\n')
print(out)
