#!/usr/bin/env python3
"""Check retained outputs against CPU goldens and compute the matched OS pair."""
import hashlib
import argparse
import json
from pathlib import Path
import re
import statistics

repo = Path(__file__).resolve().parents[2]
report = repo / 'docs/megakernel'
base = Path('/workspaces/megakernel')
parser=argparse.ArgumentParser()
parser.add_argument('--optimized',action='store_true')
parser.add_argument('--native-build',type=Path,default=base/'native')
parser.add_argument('--engine-result',type=Path,default=base/'optimization/target-reached.json')
args=parser.parse_args()
launch=base/('dps-optimized-native' if args.optimized else 'dps-l1-native')
def name(value):
    return value.replace('dps-request-','dps-optimized-') if args.optimized else value
cases = json.loads((repo / 'docs/minimal-serve/reference.json').read_text())['cases']
cases += json.loads((repo / 'docs/gpu-serve/l1-parallel-128-reference.json').read_text())['cases']

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def inspect(log_name, prefix):
    log = report / name(log_name)
    text = log.read_text()
    actual = {}
    for repeat, case, ids in re.findall(prefix + r'_OUTPUT repeat=(\d+) case=(\d+) ids=([\d,]+)', text):
        key = (int(repeat), int(case))
        assert key not in actual, key
        actual[key] = list(map(int, ids.split(',')))
    assert set(actual) == {(r, c) for r in range(4) for c in range(6)}
    assert all(ids == cases[c]['output_ids'] for (r, c), ids in actual.items())
    row_prefix = 'L1_DPS_CASE' if prefix == 'L1_DPS' else 'FRAMEWORK_LINUX_CASE'
    rows = [dict(zip(('repeat', 'case', 'input', 'output', 'request_ns', 'gpu_ns'), map(int, m)))
            for m in re.findall(row_prefix + r' repeat=(\d+) case=(\d+) input=(\d+) output=(\d+) request_ns=(\d+) gpu_ns=(\d+)', text)]
    assert len(rows) == 24
    for row in rows:
        assert row['input'] == len(cases[row['case']]['input_ids'])
        assert row['output'] == len(cases[row['case']]['output_ids'])
        row['output_tokens_per_second'] = row['output'] * 1e9 / row['request_ns']
    measured = [r for r in rows if r['repeat'] and r['case'] == 5]
    assert len(measured) == 3
    return {
        'log': log.name, 'log_sha256': sha(log), 'token_comparisons': sum(map(len, actual.values())),
        'cpu_fp32_equal': True, 'request_count': len(rows), 'all_request_timings': rows,
        'b1_128_128_median_output_tokens_per_second': statistics.median(r['output_tokens_per_second'] for r in measured),
        'b1_128_128_request_ns_median': statistics.median(r['request_ns'] for r in measured),
        'b1_128_128_gpu_ns_median': statistics.median(r['gpu_ns'] for r in measured),
        'b16': 'unsupported single-sequence framework ABI',
    }

linux = inspect('dps-request-linux-timing-boot.log', 'DPS')
native = inspect('l1-parallel-dps-request-r0.log', 'L1_DPS')
# The recorded stock run must qualify separately from the uninstrumented timing.
recorded = inspect('dps-request-native-reference-boot.log', 'DPS')
a = json.loads((report / name('dps-request-linux-timing-result.json')).read_text())
b = json.loads((report / name('l1-parallel-dps-request-r0-result.json')).read_text())
c = json.loads((report / name('dps-request-native-reference-result.json')).read_text())
assert a['reference_pass'] and not a['recording']
assert c['reference_pass'] and c['recording']
assert b['pass'] and b['parallel_pass'] and b['resources_pass'] and b['kernel_ready']
for result in (a, b, c):
    assert result['before'] == result['after']
    assert not result['needs_host_reboot']
    assert result['after']['0000:02:00.0']['vendor'] == '0x10de'
    assert result['command'][result['command'].index('-m') + 1] == ('24576' if args.optimized else '8192')
assert '-initrd' not in b['command']
text = (report / native['log']).read_text()
assert 'L1_RM_CONTEXT cpl=0 mm=none' in text
assert 'L1_DPS_PASS cases=6 repeats=4 tokens=1792 requests=24 cpl=0 mm=none no_libcuda=1' in text
audit = json.loads((args.native_build/'entry-audit.json').read_text())
assert not audit['remaining_user_entry_symbols']
assert not audit['cpu_syscall_return_instructions']
assert all(value == '0x0' for value in audit['default_user_gdt'].values())
graph = json.loads((launch/'graph.json').read_text())
compiler = json.loads((launch/'compiler.json').read_text())
assert compiler['cubin_sha256'] == graph['cubin_sha256'] == sha(launch/'parallel.cubin')
assert any(compiler['cubin_sha256'] in s for s in a['artifacts'])
assert any(compiler['cubin_sha256'] in s for s in c['artifacts'])
assert len(graph['nodes']) == 1 and graph['raw_graph_launches'] == 24
assert graph['nodes'][0]['grid'] == [170, 1, 1] and graph['nodes'][0]['block'] == [320, 1, 1]
assert b['image_sha256'] == sha(args.native_build/'arch/x86/boot/bzImage')
original_rate = 511.2405072373373
if args.optimized:
    engine=json.loads(args.engine_result.read_text())
    assert engine['qualified'] and engine['eligible_rate'] is not None
    original_rate=engine['eligible_rate']
ratio = native['b1_128_128_median_output_tokens_per_second'] / linux['b1_128_128_median_output_tokens_per_second']
result = {
    'pass': True, 'boundary': 'warm request: complete prefill + 128 generated IDs, B1, 128 input, no networking/tokenization/startup',
    'upstream': 'emmanuelalo52/Qwen3-0.6B-megakernel-RTX-5090@5bb05f54c1339a8d1ccc8968ca2278772f38b120',
    'selected_precision': 'FP16 weights/activation, exact CPU/FP32 token goldens on tested six cases',
    'cubin_sha256': compiler['cubin_sha256'],
    'model_image': json.loads((base / 'results/dps-fp16-image.json').read_text()),
    'source_export': 'linux source commit 805e7ba2d809bc1d2993153850cbc5ce9868345b',
    'native_driver': 'nvidia-modelos source commit 3751c47901dccc668830e38f8970c06788a4e314',
    'native_image_sha256': b['image_sha256'], 'resource_trace_sha256': b['resource_trace_sha256'],
    'linux_stock': linux, 'modelos_kernel_only': native, 'stock_recorded_correctness': recorded,
    'original_linux_auto_clc_b1_output_tokens_per_second': original_rate,
    'same_cubin_modelos_over_linux': ratio,
    'same_cubin_observed_percent_difference': (ratio - 1) * 100,
    'compatible_linux_over_original_linux': linux['b1_128_128_median_output_tokens_per_second'] / original_rate,
    'modelos_over_original_linux': native['b1_128_128_median_output_tokens_per_second'] / original_rate,
    'attribution': 'Same-cubin observed difference is 0.69%, not a proven OS gain: sequential boots, unlocked GPU clocks, no randomized thermal control. GPU globaltimer spans nearly all measured request time. Approximately 30% loss from original Linux is the compatibility/ABI/configuration path, not the OS.',
    'limitations': ['B16 unsupported', 'context 256 in native adapter', 'shape/model specific research framework',
                    'no TCP serving measurement', 'bank-4 TMA device builtin remains unsupported by native loader; upstream emulated copy path used',
                    'other engines have no same-engine ModelOS pair; OS contribution unknown',
                    '7.98 vs 360.06 is a cross-engine/precision comparison, not an OS speedup'],
    'static_entry_audit': audit,
}
if args.optimized:
    result['optimized_linux_framework_b1_output_tokens_per_second']=result.pop('original_linux_auto_clc_b1_output_tokens_per_second')
    result['compatible_linux_over_optimized_engine']=result.pop('compatible_linux_over_original_linux')
    result['modelos_over_optimized_engine']=result.pop('modelos_over_original_linux')
    result['original_reference_linux_b1_output_tokens_per_second']=511.2
    result['engine_config']=engine['config']
    result['engine_source_sha256']=engine['kernel_source_sha256']
    result['engine_extension_sha256']=engine['extension_sha256']
    result['attribution']=('Observed identical-cubin OS delta %.4f%%; sequential boots and unlocked GPU clocks do not establish causality. '
        'The separate optimized Torch-engine to four-pointer native-compatible path gap includes copy/barrier/ABI differences and is not an OS cost.'
        % ((ratio-1)*100))
    result['limitations'][-1]='The change from the 7.98 prototype is a cross-engine/precision comparison, not an OS speedup'
output=report/('optimization/native-paired-results.json' if args.optimized else 'paired-results.json')
output.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k: result[k] for k in ('pass', 'same_cubin_modelos_over_linux', 'same_cubin_observed_percent_difference')}, indent=2))
