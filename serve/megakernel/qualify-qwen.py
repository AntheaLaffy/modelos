#!/usr/bin/env python3
"""Numerical qualification, never a speed qualification for mismatched tokens."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

parser = argparse.ArgumentParser()
parser.add_argument('--source', type=Path, required=True)
parser.add_argument('--out', type=Path, required=True)
parser.add_argument('--build-only', action='store_true')
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
import torch

spec = importlib.util.spec_from_file_location('qwen_megakernel.build', args.source / 'qwen_megakernel/build.py')
build = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build)
build.CUDA_FLAGS = [f.replace('-std=c++17', '-std=c++20') for f in build.CUDA_FLAGS]
build.get_extension()
if args.build_only:
    print('QWEN_BUILD_PASS', args.source, flush=True)
    raise SystemExit(0)
sys.modules['qwen_megakernel.build'] = build
sys.path.insert(0, str(args.source))
from qwen_megakernel.model import Decoder, load_weights

model = '/workspaces/models/qwen3-0.6b/hf'
weights, tokenizer = load_weights(model, verbose=False)
config = json.loads(Path(model, 'config.json').read_text())
inv = 1.0 / (config['rope_theta'] ** (torch.arange(0, 128, 2, dtype=torch.float32) / 128))
angles = torch.outer(torch.arange(2048, dtype=torch.float32), inv)
weights['cos_table'] = angles.cos().repeat(1, 2).bfloat16().cuda().contiguous()
weights['sin_table'] = angles.sin().repeat(1, 2).bfloat16().cuda().contiguous()
decoder = Decoder(weights=weights, tokenizer=tokenizer, verbose=False)
golden = json.loads(Path('/workspaces/repository/docs/minimal-serve/reference.json').read_text())
result = {'source': str(args.source), 'flags': build.CUDA_FLAGS, 'gpu': torch.cuda.get_device_name(),
          'capability': list(torch.cuda.get_device_capability()), 'torch': torch.__version__,
          'rope_theta': config['rope_theta'], 'cases': []}
with torch.inference_mode():
    for case in golden['cases']:
        decoder.reset()
        for token in case['input_ids'][:-1]:
            decoder.step(token)
        token = case['input_ids'][-1]
        actual = []
        for _ in case['output_ids']:
            token = decoder.step(token)
            actual.append(token)
        row = {'input_ids': case['input_ids'], 'expected': case['output_ids'], 'actual': actual,
               'equal_fp32': actual == case['output_ids']}
        result['cases'].append(row)
        (args.out / 'correctness.json').write_text(json.dumps(result, indent=2) + '\n')
        print('QWEN_CASE', len(result['cases']), row['equal_fp32'], actual[:8], flush=True)
    # Inspect final hidden/head, allowing argmax bugs to be distinguished from model-body error.
    head_logits = torch.mv(weights['lm_head_weight'].float(), decoder._norm_out)
    result['last_head_argmax_fp32'] = head_logits.argmax().item()
    result['last_selected_token'] = token
    result['last_head_top5'] = head_logits.topk(5).indices.tolist()
    result['last_hidden_finite'] = decoder._norm_out.isfinite().all().item()
    from transformers import AutoModelForCausalLM
    reference = AutoModelForCausalLM.from_pretrained(model, dtype=torch.bfloat16, attn_implementation='eager').cuda().eval()
    for row in result['cases']:
        x = torch.tensor([row['input_ids']], device='cuda')
        past = None
        expected = []
        for _ in row['expected']:
            y = reference(input_ids=x, past_key_values=past, use_cache=True, logits_to_keep=1)
            past = y.past_key_values
            x = y.logits[:, -1].argmax(-1, keepdim=True)
            expected.append(x.item())
        row['hf_bf16_ids'] = expected
        row['equal_hf_bf16'] = row['actual'] == expected
    # A common forced input distinguishes model-body drift from a lost argmax.
    layer_hidden = []
    hooks = [layer.register_forward_hook(lambda module, inputs, output:
             layer_hidden.append((output[0] if isinstance(output, tuple) else output).detach().float().clone()))
             for layer in reference.model.layers]
    first_id = result['cases'][0]['input_ids'][0]
    reference(input_ids=torch.tensor([[first_id]], device='cuda'), use_cache=False)
    for hook in hooks:
        hook.remove()
    import qwen_megakernel.model as upstream_model
    trace = []
    for layers in (1, 2, 28):
        upstream_model.NUM_LAYERS = layers
        decoder.reset()
        selected = decoder.step(first_id)
        got = decoder._hidden.float()
        expected = layer_hidden[layers - 1].view(-1)
        delta = got - expected
        logits = torch.mv(weights['lm_head_weight'].float(), decoder._norm_out)
        trace.append({'layers': layers, 'input_id': first_id, 'hidden_max_abs_error_hf_bf16': delta.abs().max().item(),
                      'hidden_relative_l2_error_hf_bf16': (delta.norm() / expected.norm()).item(),
                      'selected': selected, 'fp32_head_argmax_same_hidden': logits.argmax().item()})
    upstream_model.NUM_LAYERS = 28
    result['forced_input_trace'] = trace
    del reference
    torch.cuda.empty_cache()
    result['all_equal_fp32'] = all(c['equal_fp32'] for c in result['cases'])
    result['all_equal_hf_bf16'] = all(c['equal_hf_bf16'] for c in result['cases'])
    (args.out / 'correctness.json').write_text(json.dumps(result, indent=2) + '\n')
    # Same pinned input, 128 input and 128 output, direct ID-delivery boundary.
    shape = json.loads(Path('/workspaces/repository/docs/gpu-serve/l1-parallel-128-reference.json').read_text())
    ids = shape.get('input_ids')
    if ids is None:
        ids = shape['cases'][0]['input_ids']
    assert len(ids) == 128
    rows = []
    for repeat in range(4):
        decoder.reset()
        torch.cuda.synchronize()
        start = time.perf_counter()
        for token in ids[:-1]:
            decoder.step(token)
        token = ids[-1]
        output = []
        stamps = []
        for _ in range(128):
            token = decoder.step(token)
            output.append(token)
            stamps.append(time.perf_counter())
        elapsed = stamps[-1] - start
        if repeat:
            rows.append({'batch': 1, 'input_tokens': 128, 'output_tokens': 128,
                         'repeat': repeat, 'elapsed_seconds': elapsed, 'tokens_per_second': 128 / elapsed,
                         'decode_tokens_per_second': 127 / (stamps[-1] - stamps[0]), 'output_ids': output,
                         'qualified': result['all_equal_fp32']})
    (args.out / 'metrics.json').write_text(json.dumps({'B1': rows, 'B16': 'unsupported: upstream single-sequence ABI'}, indent=2) + '\n')
print('QWEN_QUALIFICATION_DONE', args.out, result['all_equal_fp32'], result['all_equal_hf_bf16'], flush=True)
