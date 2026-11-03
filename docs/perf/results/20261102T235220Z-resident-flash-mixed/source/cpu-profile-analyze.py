#!/usr/bin/env python3
"""Clip native perf sample points to each actual resident-benchmark cohort."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import subprocess

parser = argparse.ArgumentParser()
parser.add_argument('run', type=Path)
args = parser.parse_args()
manifest = json.loads((args.run / 'manifest.json').read_text())
raw = Path(manifest['raw'])
perf = Path('/tmp/modelos-perf/perf-root/usr/bin/perf')
env = dict(os.environ, LD_LIBRARY_PATH='/tmp/modelos-perf/perf-root/usr/lib/x86_64-linux-gnu')
command = [str(perf), 'script', '--ns', '-F', 'tid,time,period,ip,sym,dso', '-i', str(raw / 'cpu.data')]
if (raw / 'guest-kallsyms.txt').exists():
    command += ['--kallsyms', str(raw / 'guest-kallsyms.txt')]
cohorts = []
for path in sorted(args.run.glob('*-16-b*-*.json')):
    row = json.loads(path.read_text())
    cohorts.append(dict(case_file=path.name, shape=row['shape'], batch=row['batch'],
                        cache=row['cache'], start=min(r['sent'] for r in row['records']),
                        end=max(r['done'] for r in row['records']), periods=Counter(),
                        sample_count=0, symbol_periods=Counter()))


def category(frames):
    leaf = frames[0] if frames else ''
    stack = '\n'.join(frames)
    if 'libgomp' in leaf:
        return 'openmp_runtime_and_synchronization'
    if 'mul_mat_id' in stack:
        return 'cpu_expert_operator'
    if 'ggml_vec_dot' in leaf:
        return 'cpu_dot_arithmetic_operator_unresolved'
    if any(x in leaf for x in ('libToolsInjection', 'libcupti', 'libnsys')):
        return 'profiler'
    if any(x in leaf for x in ('tcp_', 'sock_', 'inet_', 'ip_rcv', 'ip_local', '__sys_recv', '__sys_send')):
        return 'kernel_network'
    if any(x in leaf for x in ('handle_mm_fault', 'filemap_fault', 'alloc_pages', 'page_fault', 'kmalloc', 'vmalloc')):
        return 'allocation_or_page_fault'
    if any(x in leaf for x in ('schedule', 'futex', 'try_to_wake_up')):
        return 'kernel_scheduling'
    if any(x in stack for x in ('nlohmann', 'httplib', 'server_prompt', 'server_task')):
        return 'server_protocol_and_scheduler'
    if any(x in stack for x in ('llama_vocab', 'llama_tokenize', 'llama_detokenize')):
        return 'tokenization'
    if any(x in leaf for x in ('malloc', 'free', 'operator new', 'operator delete')):
        return 'user_allocation'
    if 'libcuda' in leaf or 'ggml_backend_cuda' in leaf:
        return 'cuda_host_driver_or_submission'
    return 'other_or_unresolved'


def admit(sample):
    if sample is None:
        return
    timestamp, period, frames = sample
    for row in cohorts:
        if row['start'] <= timestamp < row['end']:
            row['periods'][category(frames)] += period
            row['symbol_periods'][frames[0] if frames else '[no stack]'] += period
            row['sample_count'] += 1


header = re.compile(r'^\s*(\d+)\s+(\d+\.\d+):\s+(\d+)\s*$')
stderr = (args.run / 'cpu-script-stderr.txt').open('w')
process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=stderr, env=env, text=True)
sample = None
for line in process.stdout:
    match = header.match(line)
    if match:
        admit(sample)
        sample = (float(match[2]), int(match[3]), [])
    elif line.startswith('\t') and sample is not None:
        sample[2].append(line.strip())
admit(sample)
assert process.wait() == 0
stderr.close()
for row in cohorts:
    row['sampled_cpu_seconds_by_category'] = {k: v / 1e9 for k, v in row.pop('periods').items()}
    row['top_leaf_symbols'] = [{'frame': k, 'sampled_cpu_seconds': v / 1e9}
                               for k, v in row.pop('symbol_periods').most_common(20)]
    assert row['sample_count'] > 0, row['case_file']
receipt = dict(command=command, machine=manifest['machine'], date_utc=manifest['date_utc'],
               event_filter=json.loads((args.run / 'cpu-profile-command.json').read_text()),
               cohorts=cohorts,
               boundary='Native perf cpu-clock period weights, sample points clipped to same-guest monotonic min(sent)..max(done) for each cohort. Quality and warmups excluded.',
               limits='Sampling estimates CPU core-seconds, not exclusive wall time. Periods may straddle boundaries by a sampling interval. OpenMP runtime includes synchronization/spinning; expert operator uses observed call-chain names. Unknown symbols remain unassigned. User-only captures exclude kernel CPU.')
(args.run / 'cpu-decomposition.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps([{'case': r['case_file'], 'samples': r['sample_count'],
                   'cpu_seconds': r['sampled_cpu_seconds_by_category']} for r in cohorts]))
