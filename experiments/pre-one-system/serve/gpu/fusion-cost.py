#!/usr/bin/env python3
"""Check existing-production fusion against the unchanged full feedback vector."""
import importlib.util
import json
import os
from pathlib import Path
import statistics
import torch
from sglang.benchmark import one_batch as upstream
spec=importlib.util.spec_from_file_location('graph_boundaries',Path(__file__).with_name('graph-boundaries.py'))
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);modify=m.Boundaries()
out=Path(os.environ['GPU_BOUNDARY_OUT']);expected=json.loads((out/'reference-tokens.json').read_text())
inputs=json.loads(Path(os.environ['GPU_REFERENCE_INPUT']).read_text());prepare=upstream.prepare_synthetic_inputs_for_latency_test
original=upstream.latency_test_run_once

def real_inputs(batch,length,custom_inputs=None):
    assert length==128
    return prepare(batch,length,[inputs]*batch)
upstream.prepare_synthetic_inputs_for_latency_test=real_inputs

@torch.no_grad()
def experiment(*args,**kwargs):
    output_len=args[6]if len(args)>6 else kwargs['output_len']
    if output_len!=128:return original(*args,**kwargs)
    runner=args[1];batch_size=args[4];samples=[];trace=None
    for repeat in range(6):
        runner.clear();modify.active=None;modify.samples=[]
        ids,_,batch=runner.extend(real_inputs(batch_size,128));runner.synchronize();tokens=[ids.cpu().tolist()]
        for _ in range(127):
            modify.active=('empty','tail',0)
            ids,_=runner.decode(ids,batch);runner.synchronize();tokens.append(ids.cpu().tolist())
        modify.active=None
        assert tokens==expected,('Fused production token gate failed',repeat)
        times=modify.timings();assert len(times)==127
        if repeat:samples.append(statistics.mean(times))
        runner.cleanup(batch)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA])as prof:
        g=modify.last_graph;exec_graph=modify.variants[id(g),'empty','tail',0][0]
        m.call(m.d.cuGraphLaunch,exec_graph,m.d.CUstream(torch.cuda.current_stream().cuda_stream));torch.cuda.synchronize()
    trace=out/'fusion.trace.json';prof.export_chrome_trace(str(trace))
    kernels=[e for e in json.loads(trace.read_text())['traceEvents']if e.get('cat')=='kernel']
    assert not any('store_kvcache'in e['name']for e in kernels),'KV store was not fused away'
    baseline=json.loads((out/'boundary-cost.json').read_text())
    before=next(r['model_graph_ms']for r in baseline['rows']if r['added']==0)
    ms=statistics.median(samples)
    result=dict(pass_=True,batch=batch_size,original_graph_ms=before,fused_graph_ms=ms,saved_ms=before-ms,normal_samples_ms=samples,kernels=len(kernels),gate_tokens_per_request=128*batch_size,checked_requests=6,
        boundary='Diagnostic Linux shared plan-v2 small guest; tuned Qwen3-0.6B BF16 128/128. Fused existing SGLang QK/RoPE KV-pack production source, scatter to existing paged token pool. CUDA events around one cloned model graph, mean127 feedback decode steps, median5; original full feedback vector exact. No HTTP/prefill/sampler/metadata time; not a complete-request throughput result or ModelOS gain.')
    (out/'fusion-cost.json').write_text(json.dumps(result,indent=2)+'\n');print('GPU_PRODUCTION_FUSION',json.dumps(result),flush=True)
    return dict(run_name='production-fusion-diagnostic',batch_size=batch_size,input_len=128,output_len=128)
upstream.latency_test_run_once=experiment
upstream.cli_main()
