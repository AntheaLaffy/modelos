"""Profile the accepted engine through SGLang's official one-batch harness."""
import json
from pathlib import Path

from sglang.benchmark import one_batch as upstream

reference = json.loads(Path('/workspaces/repository/docs/gpu-serve/l1-parallel-128-reference.json').read_text())['cases'][0]['input_ids']
assert len(reference) == 128
prepare = upstream.prepare_synthetic_inputs_for_latency_test


def real_inputs(batch_size, input_len, custom_inputs=None):
    assert input_len == len(reference)
    return prepare(batch_size, input_len, [reference] * batch_size)


upstream.prepare_synthetic_inputs_for_latency_test = real_inputs
start = upstream.start_profile


def start_one_step(activities, *args, **kwargs):
    result = start(activities, *args, **kwargs)
    # Upstream returns None for CUDA_PROFILER, but its decode loop only calls
    # stop_profile for a non-None handle. Keep the existing start/stop APIs.
    return 'cuda_profiler' if 'CUDA_PROFILER' in activities else result


upstream.start_profile = start_one_step
stop = upstream.stop_profile


def stop_one_step(profiler, activities, *args, **kwargs):
    if 'CUDA_PROFILER' in activities:
        profiler = None
        kwargs['save_trace'] = False
    return stop(profiler, activities, *args, **kwargs)


upstream.stop_profile = stop_one_step
upstream.cli_main()
