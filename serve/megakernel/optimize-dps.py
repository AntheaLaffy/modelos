#!/usr/bin/env python3
"""Gate one DPS configuration against the pinned CPU tokens, then time it."""
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time
import torch

base = Path('/workspaces/megakernel')
repo = Path('/workspaces/repository')
config = json.loads(Path(os.environ['DPS_EXPERIMENT']).read_text())
out = base / 'optimization/results' / config['name']
out.mkdir(parents=True, exist_ok=True)
source = Path(config['source'])
sys.path.insert(0, str(source))
from qwen_dps import DpsDecoder, load_weights
weights, tokenizer, hf = load_weights('/workspaces/models/qwen3-0.6b/hf')
decoder = DpsDecoder(weights, tokenizer, sched=config['sched'])
del hf
torch.cuda.empty_cache()
info = decoder.info()
result = {'config': config, 'runtime': info, 'gpu': torch.cuda.get_device_name(),
          'torch': torch.__version__, 'cases': [], 'timings': [],
          'kernel_source_sha256': hashlib.sha256((source/'cuda/qwen_dps_megakernel.cu').read_bytes()).hexdigest(),
          'extension_sha256': hashlib.sha256(Path(decoder.ext.__file__).read_bytes()).hexdigest()}
short = json.loads((repo/'docs/minimal-serve/reference.json').read_text())['cases']
shape = json.loads((repo/'docs/gpu-serve/l1-parallel-128-reference.json').read_text())['cases'][0]
with torch.inference_mode():
    for i, case in enumerate(short):
        actual = decoder.generate_ids(case['input_ids'], len(case['output_ids']))
        row = dict(case=i, input_ids=case['input_ids'], expected=case['output_ids'],
                   actual=actual, equal=actual == case['output_ids'],
                   matching_positions=sum(a == b for a,b in zip(actual,case['output_ids'])),
                   launch=list(decoder.last_launch))
        result['cases'].append(row)
        print('DPS_SHORT', config['name'], i, row['equal'], flush=True)
    # One full 128/128 warm request also supplies the long numerical gate.
    actual = decoder.generate_ids(shape['input_ids'], 128)
    result['warm_output'] = actual
    result['warm_equal'] = actual == shape['output_ids']
    result['short_matching_positions'] = sum(r['matching_positions'] for r in result['cases'])
    result['qualified'] = all(r['equal'] for r in result['cases']) and result['warm_equal']
    if result['qualified']:
        for repeat in range(1,4):
            torch.cuda.synchronize()
            start = time.perf_counter()
            ids = decoder.generate_ids(shape['input_ids'],128)
            elapsed = time.perf_counter()-start
            row = dict(repeat=repeat, elapsed_seconds=elapsed, output_ids=ids,
                       equal=ids==shape['output_ids'], tokens_per_second=128/elapsed,
                       launch=list(decoder.last_launch))
            result['timings'].append(row)
            result['qualified'] &= row['equal']
        if result['qualified']:
            result['median_output_tokens_per_second'] = statistics.median(r['tokens_per_second'] for r in result['timings'])
            result['speedup_over_511_2'] = result['median_output_tokens_per_second']/511.2
result['eligible_rate'] = result.get('median_output_tokens_per_second') if result['qualified'] else None
(out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
print('DPS_EXPERIMENT',config['name'],result['qualified'],result['eligible_rate'],flush=True)
raise SystemExit(0 if result['qualified'] else 2)
