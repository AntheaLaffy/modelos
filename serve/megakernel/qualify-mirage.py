#!/usr/bin/env python3
"""Run the mocha branch's Qwen demo with pinned IDs and retained full outputs."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import time
import traceback

parser = argparse.ArgumentParser()
parser.add_argument('--batch', type=int, choices=(1, 16), default=1)
parser.add_argument('--case', type=int, default=5)
parser.add_argument('--tokens-per-batch', type=int, default=None)
args = parser.parse_args()
base = Path('/workspaces/megakernel')
repo = Path('/workspaces/repository')
tokens_per_batch = args.tokens_per_batch or args.batch
out = base / 'results' / (f'mirage-b{args.batch}-case{args.case}' + (f'-tokens{tokens_per_batch}' if args.tokens_per_batch else ''))
out.mkdir(parents=True, exist_ok=True)
cases = json.loads((repo / 'docs/minimal-serve/reference.json').read_text())['cases']
cases += json.loads((repo / 'docs/gpu-serve/l1-parallel-128-reference.json').read_text())['cases']
case = cases[args.case]
source = base / 'mirage-mocha/demo/qwen3/demo.py'
text = source.read_text()
old = 'model_inputs = tokenizer([text], return_tensors="pt").to(model.device)'
assert text.count(old) == 1
text = text.replace(old, 'model_inputs = type("PinnedInputs", (), {"input_ids": torch.tensor(' + repr([case['input_ids']]) + ', device=model.device)})()')
runtime = (base / 'mirage-mocha/include/mirage/persistent_kernel/runtime_header.h').read_text()
worker_cap = int(re.search(r'MAX_NUM_WORKERS\s*=\s*(\d+)', runtime)[1])
old = 'num_workers, num_schedulers = mi.get_configurations_from_gpu(rank)'
assert text.count(old) == 1
text = text.replace(old, old + '\n        num_workers = min(num_workers, ' + str(worker_cap) + ')\n        num_schedulers = 4 * (torch.cuda.get_device_properties(rank).multi_processor_count - num_workers)')
result = {'branch_revision': '5b3acb6c11d986cedfa099c47f5f6e77b8183865', 'batch': args.batch,
          'tokens_per_batch': tokens_per_batch, 'case': args.case, 'input_ids': case['input_ids'], 'expected': case['output_ids'],
          'worker_cap_from_framework_source': worker_cap,
          'adapter': 'replace tokenizer output with pinned input IDs; max sequence = prompt + output budget',
          'upstream_demo_sha256': hashlib.sha256(source.read_bytes()).hexdigest()}
(out / 'adapter-demo.py').write_text(text)
sys.path.insert(0, str(base / 'mirage-mocha/demo/qwen3'))
sys.argv = [str(source), '--use-mirage', '--model', '/workspaces/models/qwen3-0.6b/hf',
            '--max-seq-length', str(len(case['input_ids']) + len(case['output_ids'])),
            '--max-num-batched-requests', str(args.batch), '--max-num-batched-tokens', str(tokens_per_batch),
            '--max-num-pages', '16', '--page-size', '4096', '--ignore-eos',
            '--no-use-cutlass-kernel', '--output-dir', str(out / 'compiled')]
state = {'__name__': '__main__', '__file__': str(source)}
try:
    exec(compile(text, str(source), 'exec'), state)
    import torch
    torch.cuda.synchronize()
    actual = state['tokens'][:, len(case['input_ids']):].tolist()
    result['actual'] = actual
    result['all_equal_fp32'] = all(row == case['output_ids'] for row in actual)
    result['status'] = 'ran'
    result['gpu'] = torch.cuda.get_device_name()
    # The demo's GPU event spans the full MPK invocation, excluding compilation.
    elapsed = state['run_time'] / 1000
    result['first_run_gpu_seconds'] = elapsed
    result['first_run_diagnostic_tokens_per_second'] = args.batch * len(case['output_ids']) / elapsed
    result['timings'] = []
    result['qualification'] = ('first run equal; requires a fresh MPK scheduler per repeat before timing'
                               if result['all_equal_fp32'] else 'numerically unqualified')
    # Resetting public tensors does not reinitialize MPK's internal scheduler.
    # Reinvoking it can return immediately with zero outputs: never time that.
except BaseException as error:
    result['status'] = 'failed'
    result['error'] = repr(error)
    result['traceback'] = traceback.format_exc()
    print(result['traceback'], flush=True)
finally:
    (out / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
print('MIRAGE_QUALIFICATION', out, result['status'], flush=True)
raise SystemExit(0 if result.get('all_equal_fp32') else 1)
