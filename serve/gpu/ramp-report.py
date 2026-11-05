#!/usr/bin/env python3
"""Join normal CUPTI and independent NCU bytes without using NCU latency."""
import argparse
from collections import defaultdict
import csv
import io
import json
from pathlib import Path
import statistics
p=argparse.ArgumentParser();p.add_argument('measure',type=Path);a=p.parse_args()
events=json.loads((a.measure/'ramp-trace.json').read_text())['traceEvents']
graphs=defaultdict(list)
for e in events:
    if e.get('cat')=='kernel':graphs[e['args']['graph id']].append(e)
text=(a.measure/'ramp-ncu.csv').read_text();kernels=defaultdict(dict)
for row in csv.DictReader(io.StringIO(text[text.index('"ID",'):])):
    kernels[int(row['ID'])][row['Metric Name']]=float(row['Metric Value'].replace(',',''))
assert sorted(kernels)==list(range(511))
rows=[];at=0
for _,events in sorted(graphs.items(),key=lambda item:len(item[1])):
    assert len(events)%5==0
    count=len(events)//5;assert count in(1,10,100,400)
    assert all(e['name']=='read_reduce' for e in events)
    events.sort(key=lambda e:e['ts']);active=sum(e['dur']for e in events)/5000
    spans=[];unions=[]
    for i in range(0,len(events),count):
        group=events[i:i+count];end=group[0]['ts'];union=0
        for e in group:
            union+=max(0,e['ts']+e['dur']-max(end,e['ts']));end=max(end,e['ts']+e['dur'])
        spans.append((end-group[0]['ts'])/1000);unions.append(union/1000)
    counters=[kernels[at+i]for i in range(count)];at+=count
    dram=sum(r['dram__bytes_op_read.sum']for r in counters)
    sectors=sum(r['lts__t_sectors_op_read.sum']for r in counters)
    hit=sum(r['lts__t_sector_op_read_hit_rate.pct']*r['lts__t_sectors_op_read.sum']for r in counters)/sectors
    rows.append(dict(dispatches=count,normal_kernel_sum_ms=active,normal_span_ms=statistics.mean(spans),
        normal_gap_ms=statistics.mean(spans)-statistics.mean(unions),overlap_ms=active-statistics.mean(unions),
        DRAM_read_GB=dram/1e9,read_GBs=dram/active/1e6,L2_read_GB=sectors*32/1e9,L2_read_hit_pct=hit))
assert at==511
result=dict(boundary='Diagnostic Linux VFIO RTX5090; 1GiB disjoint read/reduce CUDA graphs; CUPTI five replays; independent NCU application replay cache-control none. No model/TCP/token gate; no NCU durations used.',rows=rows,
    limits='Counts do not separate TLB, CTA launch/ramp, cache-maintenance or memory completion serialization. Low L2 hit rate is expected for streaming beyond L2 and does not prove cold-cache overhead.')
(a.measure/'joined.json').write_text(json.dumps(result,indent=2)+'\n')
for row in rows:print(json.dumps(row))
