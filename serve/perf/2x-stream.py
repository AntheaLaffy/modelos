#!/usr/bin/env python3
"""Attained read-only DRAM bandwidth, with an independently counted NCU range."""
import argparse
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

import torch
import triton
import triton.language as tl


@triton.jit
def read_reduce(x, out, N: tl.constexpr, BLOCK: tl.constexpr):
    p = tl.program_id(0)
    offsets = p * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(x + offsets, offsets < N, 0)
    tl.store(out + p, tl.sum(values, 0))


parser = argparse.ArgumentParser()
parser.add_argument('--out', type=Path, required=True)
parser.add_argument('--counter', action='store_true')
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(4)
if args.counter:
    best = json.loads((args.out/'stream.json').read_text())['selected']
    cases = [(best['input_bytes'], best['block'], best['warps'])]
else:
    cases = [(size << 30, block, warps) for size in (1, 2)
             for block, warps in ((2048,4),(4096,4),(8192,4),(8192,8),(16384,8))]
rows = []
for size, block, warps in cases:
    n = size // 4
    x = torch.ones(n, dtype=torch.float32, device='cuda')
    out = torch.empty(triton.cdiv(n, block), dtype=torch.float32, device='cuda')
    launch = lambda: read_reduce[(triton.cdiv(n,block),)](x,out,n,block,num_warps=warps)
    for _ in range(10): launch()
    torch.cuda.synchronize()
    if args.counter:
        torch.cuda.profiler.start()
        launch()
        torch.cuda.synchronize()
        torch.cuda.profiler.stop()
    else:
        durations = []
        for _ in range(7):
            start,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(30): launch()
            end.record();end.synchronize()
            durations.append(start.elapsed_time(end)/30)
        assert bool(torch.all(out == block).item()), 'Streaming reduction checksum mismatch'
        row = {'input_bytes':size,'output_bytes':out.numel()*4,'block':block,'warps':warps,
               'event_ms_per_launch':durations,'median_ms':statistics.median(durations)}
        row['read_gb_s'] = size / row['median_ms'] / 1e6
        rows.append(row)
    del x,out
if not args.counter:
    selected = max(rows,key=lambda x:x['read_gb_s'])
    result = {'machine':'g485 / modelos-vfio / RTX 5090 VFIO',
              'date_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
              'torch':torch.__version__,'triton':triton.__version__,
              'device':torch.cuda.get_device_name(),'rows':rows,'selected':selected,
              'boundary':'CUDA events: 30 launches per sample, seven samples, ten warmups; float32 input, one reduction output per block; buffers exceed L2; no HTTP/model',
              'interpretation':'Maximum attained read rate in this sweep, not an architectural upper bound; conditional rooflines may be exceeded by a different access pattern.'}
    (args.out/'stream.json').write_text(json.dumps(result,indent=2)+'\n')
    print('STREAM_SELECTED',json.dumps(selected),flush=True)
    ncu='/workspaces/build/perf/ncu/opt/nvidia/nsight-compute/2026.3.1/ncu'
    command=[ncu,'--replay-mode','range',
             '--clock-control','none','--cache-control','none','--metrics',
             'dram__bytes_op_read.sum,dram__bytes_op_write.sum,gpu__time_duration.sum',
             '--csv','--log-file',str(args.out/'stream-ncu.csv'),
             sys.executable,__file__,'--counter','--out',str(args.out)]
    (args.out/'stream-ncu-command.json').write_text(json.dumps(command,indent=2)+'\n')
    subprocess.run(command,check=True)
