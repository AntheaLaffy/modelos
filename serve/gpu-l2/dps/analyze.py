#!/usr/bin/env python3
"""Recheck all retained DPS tokens and report explicitly functional timings."""
import argparse
import hashlib
import json
import re
import statistics
import subprocess
import sys
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('variant')
p.add_argument('--require-windows', action='store_true')
p.add_argument('--require-gmc', action='store_true')
p.add_argument('--inputs', type=Path, default=Path('/workspaces/l2/dps/inputs'))
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
assert re.fullmatch('[a-z0-9-]+', a.variant)
root = Path('/workspaces/traces/l2/native') / a.variant
s = json.loads((root / 'summary.json').read_text())
text = (root / 'boot.log').read_text()
assert s['passed'] and s['counts']['overflow'] == 0
cases = json.loads((a.inputs / 'reference.json').read_text())['cases']
cases += json.loads((a.inputs / 'reference-128.json').read_text())['cases']
assert len(cases) == 6
actual = {}
for repeat, case, ids in re.findall(r'L1_DPS_OUTPUT repeat=(\d+) case=(\d+) ids=([\d,]+)', text):
    key = int(repeat), int(case)
    assert key not in actual
    actual[key] = list(map(int, ids.split(',')))
assert set(actual) == {(r, c) for r in range(4) for c in range(6)}
for (_, case), ids in actual.items():
    assert ids == cases[case]['output_ids']
assert sum(map(len, actual.values())) == 1792
rows = []
for v in re.findall(r'L1_DPS_CASE repeat=(\d+) case=(\d+) input=(\d+) output=(\d+) request_ns=(\d+) gpu_ns=(\d+)', text):
    row = dict(zip(('repeat', 'case', 'input', 'output', 'request_ns', 'gpu_ns'), map(int, v)))
    assert row['input'] == len(cases[row['case']]['input_ids'])
    assert row['output'] == len(cases[row['case']]['output_ids'])
    assert row['request_ns'] > 0 and row['gpu_ns'] > 0
    row['output_tokens_per_second'] = row['output'] * 1e9 / row['request_ns']
    rows.append(row)
assert len(rows) == 24 and len({(r['repeat'], r['case']) for r in rows}) == 24
warm = [r for r in rows if r['repeat'] > 0 and r['case'] == 5]
assert len(warm) == 3
for marker in ('direct-state-unmap', 'direct-weights-unmap', 'direct-error-unmap', 'direct-host-unmap', 'direct-local-unmap', 'direct-group-release'):
    assert f'L1_REPLAY_CALL {marker} status=0x00000000' in text
assert 'L1_RM_FREE status=0x00000000' in text and 'pid1_mm=none' in text
assert 'L1_RM_CONTEXT cpl=0 mm=none' in text
assert 'L1_DPS_BAD' not in text and 'L1_RM_PROBE_FAIL' not in text
manifest = json.loads((a.inputs / 'manifest.json').read_text())
built=json.loads((root/'measurement.json').read_text())['guest']['build_inputs']['workload']
for name in ('engine_cubin_sha256','engine_source_sha256','weights_sha256'):
    assert built[name]==manifest[name],name
frozen=built.get('input_files',built.get('inputs'))
for name in ('reference.json','reference-128.json','graph.json','compiler.json'):
    assert frozen[name]==manifest['input_files'][name],name

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from artifacts import materialize
with materialize(root / 'vmlinux') as elf:
    check = subprocess.run(['python3', str(Path(__file__).resolve().parents[3] / 'kernel/audit-entry.py'), str(elf)], capture_output=True, text=True, check=True)
    audit = json.loads(check.stdout)
d_elf = json.loads((root / 'measurement.json').read_text())['artifacts']['vmlinux']['sha256']
windows=[]
for name,send,reply,reads,writes,gmc_send,gmc_reply,elapsed in re.findall(r'L2_DPS_WINDOW name=(\w+) sends=(\d+) replies=(\d+) rm_reads=(\d+) rm_writes=(\d+)(?: gmc_sends=(\d+) gmc_replies=(\d+))? elapsed_ns=(\d+)',text):
    windows.append(dict(name=name,sends=int(send),replies=int(reply),rm_reads=int(reads),rm_writes=int(writes),gmc_sends=int(gmc_send) if gmc_send else None,gmc_replies=int(gmc_reply) if gmc_reply else None,elapsed_ns=int(elapsed)))
h=re.search(r'L2_NATIVE_GMC sends=(\d+) replies=(\d+)',text)
gmc=dict(sends=int(h[1]),replies=int(h[2])) if h else None
if windows or a.require_windows or a.require_gmc:
    assert [x['name'] for x in windows]==['prepare','upload','requests']
    assert len(s['launch_phases'])==1
    for key in ('sends','replies','rm_reads','rm_writes'):
        assert sum(x[key] for x in windows)<=s['launch_phases'][0][key],key
    assert next(x['elapsed_ns'] for x in windows if x['name']=='requests')>=sum(x['request_ns'] for x in rows)
if a.require_gmc:
    assert gmc is not None and all(x['gmc_sends'] is not None and x['gmc_replies'] is not None for x in windows)
    assert sum(x['gmc_sends'] for x in windows)<=gmc['sends']
    assert sum(x['gmc_replies'] for x in windows)<=gmc['replies']
d = dict(variant=a.variant, driver=s['driver_commit'], kernel=s['kernel_commit'],
         boot_sha256=hashlib.sha256((root / 'boot.log').read_bytes()).hexdigest(),
         input_manifest=manifest, entry_audit=audit, entry_audit_elf_sha256=d_elf,
         cpu_fp32_equal=True, token_comparisons=1792,
         requests=24, prompts=6, repeats=4, all_request_timings=rows,
         functional_b1_128_128_median_output_tokens_per_second=statistics.median(r['output_tokens_per_second'] for r in warm),
         functional_b1_128_128_median_request_ns=statistics.median(r['request_ns'] for r in warm),
         functional_b1_128_128_median_gpu_ns=statistics.median(r['gpu_ns'] for r in warm),
         conditions='Optimized Qwen DPS; FP16 weights; B1; 170 CTAs/320 threads; no TCP; 6-GiB/two-vCPU KVM guest; 24 serial requests. First repetition excluded from the three-repeat 128/128 timing median.',
         timing_limit='Functional observation on a shared host. No matched current Linux/full-RM timing control, SLO, energy, or OS causal-speedup claim. Request duration includes submission/completion, excludes setup/weight upload.',
         cleanup='Group destroyed before five explicit GPU VA unmaps; checked root free and watchdog completion. Device-owned GSP queue persists.',
         control_windows=windows, gmc_counts=gmc, outer_launch_window=s['launch_phases'],
         window_limit='Aggregate existing RM hooks across all CPUs/IRQs. Prepare covers upload of code/constant/QMD metadata; upload covers the model copy; requests excludes later token-log printing. Adjacent snapshots are not a CPU instruction/cycle trace or proof of no direct MMIO.',
         counts=s['counts'], cpu_created=s['cpu_created'], cpu_classes=s['cpu_classes'],
         gsp_alloc_ok=s['gpu_alloc_ok'], gsp_alloc_failed=s['gpu_alloc_failed'],
         register_offsets=s['register_offsets'], host_after=s['host_after'])
a.output.write_text(json.dumps(d, indent=2) + '\n')
print('L2_DPS_NUMERICAL_PASS', a.variant, 1792, d['functional_b1_128_128_median_output_tokens_per_second'])
