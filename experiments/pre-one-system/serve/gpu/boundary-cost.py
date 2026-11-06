#!/usr/bin/env python3
"""Marginal graph-boundary cost on the unchanged captured production program."""
import importlib.util
import json
import os
from pathlib import Path
import random
import statistics
import sys
import torch
from sglang.benchmark import one_batch as upstream

spec=importlib.util.spec_from_file_location('graph_boundaries',Path(__file__).with_name('graph-boundaries.py'))
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
modify=m.Boundaries()
out=Path(os.environ['GPU_BOUNDARY_OUT']);out.mkdir(parents=True,exist_ok=True)
reference_input=json.loads(Path(os.environ['GPU_REFERENCE_INPUT']).read_text())
prepare=upstream.prepare_synthetic_inputs_for_latency_test

def real_inputs(batch,input_len,custom_inputs=None):
    assert input_len==128
    return prepare(batch,input_len,[reference_input]*batch)
upstream.prepare_synthetic_inputs_for_latency_test=real_inputs
original=upstream.latency_test_run_once

@torch.no_grad()
def experiment(*args,**kwargs):
    # Keep the production harness's original short warmup intact.
    output_len=args[6]if len(args)>6 else kwargs['output_len']
    if output_len!=128:return original(*args,**kwargs)
    runner=args[1];batch_size=args[4]
    def request(case,record):
        modify.active=None;modify.samples=[]
        runner.clear();reqs=real_inputs(batch_size,128)
        ids,_,batch=runner.extend(reqs);runner.synchronize();tokens=[ids.cpu().tolist()]
        for _ in range(127):
            modify.active=case if record else None
            ids,_=runner.decode(ids,batch);runner.synchronize()
            tokens.append(ids.cpu().tolist())
        modify.active=None
        times=modify.timings()if record else[]
        runner.cleanup(batch)
        assert len(times)==127 if record else not times
        return tokens,times
    expected,_=request(None,False)
    (out/'reference-tokens.json').write_text(json.dumps(expected)+'\n')
    # Clone-only is the paired control; all variants use one graph launch.
    cases=[('empty','tail',0)]+[(kind,placement,n)for kind in ['empty','assert']for placement in ['tail','edges']for n in [1,10,100,400]]
    # Warm/instantiate and check full feedback vectors before timed repetitions.
    for case in cases:
        tokens,_=request(case,True);assert tokens==expected,('warm token gate',case)
    measurements={case:[]for case in cases};rng=random.Random(86)
    for repeat in range(5):
        order=list(cases);rng.shuffle(order)
        for case in order:
            tokens,times=request(case,True);assert tokens==expected,('timed token gate',case,repeat)
            measurements[case].append(statistics.mean(times))
    control=statistics.median(measurements['empty','tail',0])
    rows=[]
    for case,values in measurements.items():
        kind,placement,count=case;ms=statistics.median(values)
        row=dict(kind=kind,placement=placement,added=count,model_graph_ms=ms,extra_ms=ms-control,
            marginal_us_per_added=(ms-control)*1000/count if count else None,repeats_ms=values)
        rows.append(row);print('GPU_BOUNDARY_COST',json.dumps(row),flush=True)
    result=dict(pass_=True,batch=batch_size,rows=rows,graphs=modify.describe(),
        gate_tokens_per_request=128*batch_size,qualified_requests_per_case=6,
        boundary='Diagnostic Linux shared plan-v2 small guest; tuned Qwen3-0.6B BF16 128/128. Unchanged production model graph, CUDA events around one graph launch per decode, mean127 feedback steps/request, median5 shuffled repetitions. Prefill/input metadata/sampler/HTTP excluded. Each full128-token vector matches the original worker; this is not a complete-request throughput result.',
        interpretation='assert dispatch uses existing ATen async assert(true), reading one cached bool and writing no model state. empty is a CUDA graph structural node, not a GPU kernel. Tail chains versus subdivisions of ordinary kernel-to-kernel full-completion edges; original PDL edges retained. Marginal costs include any changed scheduling/cache state and need not equal the read-ramp slope. No ModelOS attribution or speedup.')
    (out/'boundary-cost.json').write_text(json.dumps(result,indent=2)+'\n')
    # Verify dispatch survival in an independent CUPTI pass, after all timing.
    selected={('empty','tail',0),('assert','tail',400),('empty','edges',400),('assert','edges',400)}
    for case in selected:
        tokens,_=request(case,True);assert tokens==expected
        g=modify.last_graph;exec_graph=modify.variants[id(g),*case][0]
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA])as profiler:
            m.call(m.d.cuGraphLaunch,exec_graph,m.d.CUstream(torch.cuda.current_stream().cuda_stream));torch.cuda.synchronize()
        profiler.export_chrome_trace(str(out/('%s-%s-%d.trace.json'%case)))
    return dict(run_name='boundary-cost-diagnostic',batch_size=batch_size,input_len=128,output_len=128)

upstream.latency_test_run_once=experiment
upstream.cli_main()
