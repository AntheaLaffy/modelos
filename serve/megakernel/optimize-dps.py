#!/usr/bin/env python3
"""Gate one DPS configuration against the pinned CPU tokens, then time it."""
import hashlib
import ctypes
import json
import os
from pathlib import Path
import statistics
import struct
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
          'torch': torch.__version__, 'workspace_bytes':decoder.workspace.numel(), 'max_seq_allocated':decoder.k_cache.shape[-2], 'cases': [], 'timings': [],
          'kernel_source_sha256': hashlib.sha256((source/'cuda/qwen_dps_megakernel.cu').read_bytes()).hexdigest(),
          'extension_sha256': hashlib.sha256(Path(decoder.ext.__file__).read_bytes()).hexdigest()}
properties=torch.cuda.get_device_properties(0)
result['device_properties']={key:getattr(properties,key) for key in (
    'multi_processor_count','shared_memory_per_block','shared_memory_per_block_optin',
    'shared_memory_per_multiprocessor','regs_per_multiprocessor','total_memory')
    if hasattr(properties,key)}
# Enum values from the retained CUDA 13 driver_types.h.
try:
    runtime=ctypes.CDLL('libcudart.so.13')
    get_attribute=runtime.cudaDeviceGetAttribute
    get_attribute.argtypes=(ctypes.POINTER(ctypes.c_int),ctypes.c_int,ctypes.c_int)
    result['cuda_runtime_attributes']={}
    for label,attribute in [('shared_per_sm',81),('registers_per_sm',82),('shared_per_block_optin',97),('cluster_launch',120)]:
        value=ctypes.c_int()
        status=get_attribute(ctypes.byref(value),attribute,0)
        result['cuda_runtime_attributes'][label]={'status':status,'value':value.value if not status else None}
except OSError as error:
    result['cuda_runtime_attributes']={'unavailable':str(error)}
short = json.loads((repo/'docs/minimal-serve/reference.json').read_text())['cases']
shape = json.loads((repo/'docs/gpu-serve/l1-parallel-128-reference.json').read_text())['cases'][0]
with torch.inference_mode():
    for i, case in enumerate(short):
        print('DPS_SHORT_BEGIN',config['name'],i,flush=True)
        actual = decoder.generate_ids(case['input_ids'], len(case['output_ids']))
        row = dict(case=i, input_ids=case['input_ids'], expected=case['output_ids'],
                   actual=actual, equal=actual == case['output_ids'],
                   matching_positions=sum(a == b for a,b in zip(actual,case['output_ids'])),
                   launch=list(decoder.last_launch))
        result['cases'].append(row)
        print('DPS_SHORT', config['name'], i, row['equal'], flush=True)
    # One full 128/128 warm request also supplies the long numerical gate.
    print('DPS_WARM_BEGIN',config['name'],flush=True)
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
            if config.get('profile'):
                blob=decoder.workspace[:48].cpu().numpy().tobytes()
                start_gpu,end_gpu,first_gpu,last_gpu=[struct.unpack_from('<Q',blob,o)[0] for o in (8,16,24,40)]
                assert 0<start_gpu<=first_gpu<=last_gpu<=end_gpu
                row['phase_ns']={'prefill_to_first_output':first_gpu-start_gpu,
                    'remaining_127_decode':last_gpu-first_gpu,'kernel_tail':end_gpu-last_gpu,
                    'gpu_request':end_gpu-start_gpu,'host_copy_allocation_launch_residual':round(elapsed*1e9)-(end_gpu-start_gpu)}
            result['timings'].append(row)
            result['qualified'] &= row['equal']
        if result['qualified']:
            result['median_output_tokens_per_second'] = statistics.median(r['tokens_per_second'] for r in result['timings'])
            result['speedup_over_511_2'] = result['median_output_tokens_per_second']/511.2
result['eligible_rate'] = result.get('median_output_tokens_per_second') if result['qualified'] and not config.get('profile') else None
(out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
print('DPS_EXPERIMENT',config['name'],result['qualified'],result['eligible_rate'],flush=True)
raise SystemExit(0 if result['qualified'] else 2)
