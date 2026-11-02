#!/usr/bin/env python3
"""Adapter for pinned upstream SM120 Qwen kernel; explicit model-parameter fix."""
import json
import sys
import time
from pathlib import Path

def run(args):
    import torch
    sys.path.insert(0, '/workspaces/src/perf-qwen-megakernel')
    # Current Torch headers require C++20; change only the compile language mode.
    import importlib.util
    spec=importlib.util.spec_from_file_location('qwen_megakernel.build', '/workspaces/src/perf-qwen-megakernel/qwen_megakernel/build.py')
    build=importlib.util.module_from_spec(spec);spec.loader.exec_module(build)
    build.CUDA_FLAGS=[flag.replace('-std=c++17','-std=c++20') for flag in build.CUDA_FLAGS]
    sys.modules['qwen_megakernel.build']=build
    from qwen_megakernel.model import Decoder, load_weights
    from bench import MODEL, Meter, percentile, prompts, save
    weights, tokenizer = load_weights(MODEL, verbose=False)
    config = json.loads(Path(MODEL, 'config.json').read_text())
    theta = config['rope_theta']
    inv = 1.0 / (theta ** (torch.arange(0, 128, 2, dtype=torch.float32) / 128))
    angles = torch.outer(torch.arange(2048, dtype=torch.float32), inv)
    weights['cos_table'] = angles.cos().repeat(1, 2).bfloat16().cuda().contiguous()
    weights['sin_table'] = angles.sin().repeat(1, 2).bfloat16().cuda().contiguous()
    dec = Decoder(weights=weights, tokenizer=tokenizer, verbose=False)
    golden = json.loads(Path('docs/minimal-serve/reference.json').read_text())
    # Reference file's keys are validated, not guessed or silently skipped.
    cases = golden['cases']
    checks = []
    for c in cases:
        ids = c['input_ids']
        expected = c['output_ids']
        dec.reset()
        for tok in ids[:-1]: dec.step(tok)
        tok = ids[-1]; got = []
        for _ in expected:
            tok = dec.step(tok); got.append(tok)
        checks.append({'input_ids':ids,'expected':expected,'actual':got,'equal':got==expected})
    # Distinguish a precision change from a backend arithmetic defect.
    from transformers import AutoModelForCausalLM
    reference=AutoModelForCausalLM.from_pretrained(MODEL,torch_dtype=torch.bfloat16,attn_implementation='eager').cuda().eval()
    with torch.inference_mode():
        for c in checks:
            x=torch.tensor([c['input_ids']],device='cuda');past=None;ids=[]
            for _ in c['expected']:
                y=reference(input_ids=x,past_key_values=past,use_cache=True,logits_to_keep=1)
                past=y.past_key_values;x=y.logits[:,-1].argmax(-1,keepdim=True);ids.append(x.item())
            c['hf_bf16_ids']=ids;c['equal_hf_bf16']=c['actual']==ids
    del reference
    torch.cuda.empty_cache()
    save(args.out / 'correctness.json', {'reference':'FP32 golden sequential 5x64', 'cases':checks,
         'all_equal':all(c['equal'] for c in checks),
         'all_equal_hf_bf16':all(c['equal_hf_bf16'] for c in checks),
         'adapter_change':f'Use checkpoint RoPE theta {theta}, upstream hardcoded 10000; C++20 for current Torch headers; no upstream source modification'})
    rows = []
    for length, output in [(32,32),(128,128),(512,128)]:
        ids = prompts(1,length)[0]
        for repeat in range(4):
            dec.reset()
            with Meter() as meter:
                cpu=time.process_time();start=time.monotonic()
                for tok in ids[:-1]: dec.step(tok)
                tok=ids[-1];stamps=[];got=[]
                for _ in range(output):
                    tok=dec.step(tok);got.append(tok);stamps.append(time.monotonic())
                elapsed=time.monotonic()-start
            if repeat==0:continue
            itl=[b-a for a,b in zip(stamps,stamps[1:])]
            energy=meter.summary()
            row={'prompt_tokens':length,'requested_output_tokens':output,'batch':1,'repeat':repeat-1,
                 'tokens_per_second':output/elapsed,'elapsed_seconds':elapsed,
                 'decode_tokens_per_second':(output-1)/(stamps[-1]-stamps[0]),
                 'ttft_seconds':stamps[0]-start,'itl_p50_seconds':percentile(itl,.5),'itl_p99_seconds':percentile(itl,.99),
                 'slo_goodput_tokens_per_second':output/elapsed if stamps[0]-start<=1 and max(itl)<=.05 else 0,
                 'cpu_seconds_per_output_token':(time.process_time()-cpu)/output,'energy':energy,
                 'tokens_per_board_joule':output/energy['board_joules'] if energy['board_joules'] else None,
                 'output_ids':got,'correctness_qualified':all(c['equal_hf_bf16'] for c in checks),
                 'fp32_golden_equal':all(c['equal'] for c in checks)}
            rows.append(row);save(args.out/'metrics.json',rows)
            print('PERF_MEGAKERNEL',json.dumps(row),flush=True)
    # Real attempt deadlocked at Decoder.step under Kineto. Do not repeat it.
    save(args.out/'profile-status.json', {'supported':False,
        'reason':'20261101T191359Z-megakernel completed direct timings, then hung inside Decoder.step under Kineto; owned guest terminated, GPU remained healthy'})
    save(args.out/'backend.json',{'source':'AlpinDale/qwen_megakernel','commit':'5030e154d39ecd054df03eb4dd9c8aa8185414d1',
        'boundary':'Linux Python Decoder.step greedy ID delivery; no HTTP; B1 only; upstream default SM120 tuning',
        'unsupported':['concurrent serving','continuous batching','LoRA'],
        'maturity':'specialized research kernel; not an adopted production backend'})
