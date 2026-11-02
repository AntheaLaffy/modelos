#!/usr/bin/env python3
"""Test the upstream SM120 dynamic persistent Qwen implementation unchanged."""
import json
from pathlib import Path
import sys
import time
import torch

ROOT = Path('/workspaces/megakernel')
OUT = ROOT / 'results/qwen-dps'
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / 'qwen5090/megakernel_dynamic'))
from qwen_dps import DpsDecoder, load_weights

model_path = '/workspaces/models/qwen3-0.6b/hf'
weights, tokenizer, hf = load_weights(model_path)
decoder = DpsDecoder(weights, tokenizer, sched='auto')
golden = json.loads(Path('/workspaces/repository/docs/minimal-serve/reference.json').read_text())
result = {'gpu': torch.cuda.get_device_name(), 'capability': list(torch.cuda.get_device_capability()),
          'info': decoder.info(), 'weight_storage': 'checkpoint BF16 values converted to FP16 using the upstream loader',
          'activation_precision': 'upstream FP16', 'cases': []}
with torch.inference_mode():
    for case in golden['cases']:
        actual = decoder.generate_ids(case['input_ids'], len(case['output_ids']))
        row = {'input_ids': case['input_ids'], 'expected': case['output_ids'], 'actual': actual,
               'equal_fp32': actual == case['output_ids'], 'launch': decoder.last_launch}
        x = torch.tensor([case['input_ids']], device='cuda')
        past, expected = None, []
        for _ in case['output_ids']:
            y = hf(input_ids=x, past_key_values=past, use_cache=True, logits_to_keep=1)
            past = y.past_key_values
            x = y.logits[:, -1].argmax(-1, keepdim=True)
            expected.append(x.item())
        row['hf_fp16_ids'] = expected
        row['equal_hf_fp16'] = actual == expected
        result['cases'].append(row)
        (OUT / 'correctness.json').write_text(json.dumps(result, indent=2) + '\n')
        print('DPS_CASE', len(result['cases']), row['equal_fp32'], row['equal_hf_fp16'], actual[:8], flush=True)
    del hf
    torch.cuda.empty_cache()
    result['all_equal_fp32'] = all(c['equal_fp32'] for c in result['cases'])
    result['all_equal_hf_fp16'] = all(c['equal_hf_fp16'] for c in result['cases'])
    (OUT / 'correctness.json').write_text(json.dumps(result, indent=2) + '\n')
    shape = json.loads(Path('/workspaces/repository/docs/gpu-serve/l1-parallel-128-reference.json').read_text())['cases'][0]
    rows = []
    for repeat in range(4):
        torch.cuda.synchronize()
        start = time.perf_counter()
        ids = decoder.generate_ids(shape['input_ids'], 128)
        elapsed = time.perf_counter() - start
        assert len(ids) == 128
        if repeat:
            rows.append({'batch': 1, 'input_tokens': 128, 'output_tokens': 128,
                         'repeat': repeat, 'elapsed_seconds': elapsed, 'tokens_per_second': 128 / elapsed,
                         'output_ids': ids, 'equal_shape_fp32': ids == shape['output_ids'],
                         'qualified': result['all_equal_fp32']})
    (OUT / 'metrics.json').write_text(json.dumps({'B1': rows, 'B16': 'unsupported: one-sequence upstream request ABI',
                                                'decode_only': 'unknown: single full-request launch'}, indent=2) + '\n')
print('DPS_QUALIFICATION_DONE', result['all_equal_fp32'], result['all_equal_hf_fp16'], flush=True)
