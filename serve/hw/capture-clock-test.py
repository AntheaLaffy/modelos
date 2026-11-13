#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""CPU-only observer call wrapping and request clock-boundary regression."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root/'tools/offload'))
spec = importlib.util.spec_from_file_location('capture_requests', root/'tools/offload/capture_requests.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
include = Path(os.environ.get('CUPTI_INCLUDE', '/workspaces/venvs/perf-vllm/lib/python3.12/site-packages/nvidia/cu13/include'))
provider = r'''
#include <cupti.h>
#include <time.h>
/* HOST-only API fixture, no device code or CUDA context. A changing offset
 * proves that correlation does not require a constant clock-origin guess. */
CUptiResult CUPTIAPI cuptiGetTimestamp(uint64_t *v) {
 if(!v)return CUPTI_ERROR_INVALID_PARAMETER;
 struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);
 *v=2*((uint64_t)t.tv_sec*1000000000ULL+t.tv_nsec)+777;
 return CUPTI_SUCCESS;
}
'''
caller = r'''
#include <cupti.h>
#include <pthread.h>
#include <stdint.h>
static void *sample(void *unused) {
 (void)unused;for(unsigned i=0;i<20;i++){uint64_t t;if(cuptiGetTimestamp(&t)!=CUPTI_SUCCESS||!t)return (void *)1;}return 0;
}
int main(void) {
 pthread_t a,b;void *x,*y;pthread_create(&a,0,sample,0);pthread_create(&b,0,sample,0);
 pthread_join(a,&x);pthread_join(b,&y);
 return x||y||cuptiGetTimestamp(0)!=CUPTI_ERROR_INVALID_PARAMETER;
}
'''
with tempfile.TemporaryDirectory(prefix='modelos-capture-clock-') as directory:
    d = Path(directory)
    flags = ['cc', '-std=gnu11', '-Wall', '-Wextra', '-Werror', '-I', str(include)]
    subprocess.run(flags+['-shared', '-fPIC', '-x', 'c', '-', '-o', str(d/'provider.so')], input=provider, text=True, check=True)
    subprocess.run(flags+['-shared', '-fPIC', str(root/'tools/offload/capture_clock.c'), str(d/'provider.so'), '-Wl,-rpath,'+str(d), '-o', str(d/'bridge.so'), '-lpthread'], check=True)
    subprocess.run(flags+['-DcuptiGetTimestamp=modelos_capture_timestamp', '-x', 'c', '-', '-x', 'none', str(d/'bridge.so'), '-Wl,-rpath,'+str(d), '-lpthread', '-o', str(d/'caller')], input=caller, text=True, check=True)
    # Match the actual guest order: official CUPTI provider FIRST. Ordinary
    # symbol interposition would bypass the observer and produce no samples.
    child = subprocess.Popen([str(d/'caller')], env=dict(os.environ, LD_PRELOAD=str(d/'provider.so')+':'+str(d/'bridge.so'), MODELOS_KERNEL_CAPTURE=str(d)))
    assert child.wait() == 0
    samples, issues = m.read_clocks(d/f'clock-{child.pid}.jsonl', child.pid)
    assert len(samples) == 42 and len(issues) == 1  # ctor+40 API calls+dtor, plus actual NULL failure
    for sample in samples:
        assert 2*sample['mono_before_ns']+777 <= sample['cupti_ns'] <= 2*sample['mono_after_ns']+777
    assert all(r['pid'] == child.pid for r in samples)

    # Broad and definite windows differ, and another process's activity is
    # excluded even when its timestamp falls inside the right request window.
    clocks = [dict(event='clock_bridge', pid=17, mono_before_ns=t, mono_after_ns=t+2, cupti_ns=t*2+100, status=0)
              for t in (10, 20, 30, 40, 50)]
    clock = d/'known-clocks.jsonl'
    clock.write_text(''.join(json.dumps(r)+'\n' for r in clocks))
    activity = d/'cupti-17.jsonl'
    activity.write_text(''.join(json.dumps(r)+'\n' for r in [
        dict(event='gpu_kernel', pid=17, start_ns=125, end_ns=130, name='edge', graph=0),
        dict(event='gpu_kernel', pid=17, start_ns=145, end_ns=155, name='exact', graph=2),
        dict(event='gpu_kernel', pid=18, start_ns=145, end_ns=155, name='other_process', graph=0)]))
    request = d/'requests.jsonl'
    request.write_text(json.dumps(dict(engine=[dict(begin_ns=15, first_ns=35, input_ids=[1, 2], output_ids=[3], requested=1)]))+'\n')
    result = m.correlate([activity], clock, request, 17)['records'][0]
    assert result['begin']['lower_ns'] == 120 and result['begin']['upper_ns'] == 140
    assert result['first']['lower_ns'] == 160 and result['first']['upper_ns'] == 180
    assert result['possible_window']['kernel_activity_count'] == 2
    assert result['definite_window']['kernel_activity_count'] == 1
    assert result['definite_window']['kernels_by_name'] == {'exact': dict(count=1, summed_ns=10)}
    with activity.open('a') as stream:
        stream.write('{truncated GPU activity\n')
    incomplete = m.correlate([activity], clock, request, 17)
    assert not incomplete['clock_issues'] and len(incomplete['activity_issues']) == 1
    assert incomplete['issues'][0]['scope'] == 'activity'
    assert 'error' in m.bracket(clocks, 1)
    # Report observed clock reversal; do not manufacture an offset/window.
    broken = [dict(mono_before_ns=1, mono_after_ns=2, cupti_ns=100),
              dict(mono_before_ns=8, mono_after_ns=9, cupti_ns=50)]
    assert m.bracket(broken, 5)['error'] == 'observed clock order inconsistent'
print('PASS host clock-call wrapping with CUPTI preloaded first, concurrent samples, failed API and bounded per-PID activity correlation')
