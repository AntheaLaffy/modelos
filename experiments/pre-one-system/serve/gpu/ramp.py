#!/usr/bin/env python3
"""Split an unchanged existing read/reduce into disjoint, ordered graph nodes."""
import argparse
import importlib.util
import json
from pathlib import Path
import random
import statistics
import sys
import torch
import triton

p = argparse.ArgumentParser()
p.add_argument('--out', type=Path, required=True)
p.add_argument('--counter', action='store_true')
p.add_argument('--trace', action='store_true')
a = p.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
spec = importlib.util.spec_from_file_location('existing_stream', Path(__file__).with_name('existing_stream.py'))
k = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = k
spec.loader.exec_module(k)
torch.set_num_threads(4)
x = torch.ones(2**29, dtype=torch.float32, device='cuda')

def make_graph(size, count, block, warps):
    n = size // 4
    # Preserve exactly the same total input bytes, including any remainder.
    cuts = [n*i//count for i in range(count+1)]
    inputs = [x[cuts[i]:cuts[i+1]] for i in range(count)]
    outputs = [torch.empty(triton.cdiv(v.numel(), block), device='cuda') for v in inputs]
    def launch():
        for v, out in zip(inputs, outputs):
            k.read_reduce[(out.numel(),)](v, out, v.numel(), block, num_warps=warps)
    for _ in range(3):
        launch()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        launch()
    g.replay()
    torch.cuda.synchronize()
    for v, out in zip(inputs, outputs):
        tail = v.numel() % block or block
        assert bool(torch.all(out[:-1] == block)) and out[-1].item() == tail
    return g, (inputs, outputs)

def time_graph(g, repeats=30):
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(repeats):
        g.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / repeats

if a.counter or a.trace:
    selected = json.loads((a.out/'ramp.json').read_text())['selected']
    graphs = []
    for size in (2**30,):
        for count in (1, 10, 100, 400):
            g, keep = make_graph(size, count, selected['block'], selected['warps'])
            graphs.append((g, keep))
    if a.counter:
        torch.cuda.profiler.start()
        for g, _ in graphs:
            g.replay()
        torch.cuda.synchronize()
        torch.cuda.profiler.stop()
    else:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as prof:
            for count, (g, _) in zip((1,10,100,400), graphs):
                with torch.profiler.record_function('ramp-1GiB-n'+str(count)):
                    for _ in range(5):g.replay()
                    torch.cuda.synchronize()
        prof.export_chrome_trace(str(a.out/'ramp-trace.json'))
else:
    tuning = []
    for block, warps in ((2048,4), (4096,4), (8192,4), (8192,8), (16384,8)):
        g, keep = make_graph(2**31, 1, block, warps)
        ms = statistics.median(time_graph(g) for _ in range(3))
        tuning.append(dict(block=block, warps=warps, ms=ms))
        del g, keep
    selected = min(tuning, key=lambda r: r['ms'])
    cases = [(size, count) for size in (2**30, 2**31) for count in (1,10,100,400)]
    samples = {case: [] for case in cases}
    # Rotate order so a monotonic clock/thermal trend cannot mimic a ramp.
    rng = random.Random(86)
    for repeat in range(7):
        rng.shuffle(cases)
        for size, count in cases:
            g, keep = make_graph(size, count, selected['block'], selected['warps'])
            samples[size, count].append(time_graph(g))
            del g, keep
    rows = []
    for (size, count), values in sorted(samples.items()):
        ms = statistics.median(values)
        row = dict(input_bytes=size, dispatches=count, bytes_per_dispatch=size/count,
                   median_ms=ms, read_GBs=size/ms/1e6, samples_ms=values)
        rows.append(row)
        print('GPU_RAMP', json.dumps(row), flush=True)
    for row in rows:
        baseline = next(r['median_ms'] for r in rows if r['input_bytes']==row['input_bytes'] and r['dispatches']==1)
        row['extra_ms_vs_one']=row['median_ms']-baseline
        row['extra_us_per_additional_node']=1000*(row['median_ms']-baseline)/(row['dispatches']-1) if row['dispatches']>1 else None
    (a.out/'ramp.json').write_text(json.dumps(dict(selected=selected, tuning=tuning, rows=rows,
        device=torch.cuda.get_device_name(), torch=torch.__version__, triton=triton.__version__,
        boundary='Stock Linux VFIO RTX5090; CUDA events around 30 CUDA graph replays/sample; median7 shuffled samples; disjoint reads of fixed 1/2 GiB total; unchanged serve/perf/2x-stream.py read_reduce; no model/TCP/token gate. Logical read bytes until independent NCU counters are joined.',
        limits='Sequential CUDA graph edges; cannot isolate launch, cache maintenance, TLB or serialization from this contrast. Reduction writes and tail CTAs retained. Graph creation, checksum and warmup excluded.'), indent=2)+'\n')
