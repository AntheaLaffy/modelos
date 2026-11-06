#!/usr/bin/env python3
"""Account the excess over a DRAM-only floor, retaining L2 traffic separately."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import io
import json
from pathlib import Path
import re

p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('--batch',type=int,required=True);a=p.parse_args()

def category(name):
    n=name.lower()
    if 'splitkreduce'in n:return 'GEMM reduction'
    if any(t in n for t in ['gemm','gemv','fused_mm']):return 'Body GEMMs'
    if '_fwd_grouped_kernel_stage1'in n or '_fwd_kernel_stage2'in n:return 'Attention'
    if 'norm'in n or 'rope'in n:return 'Norm/RoPE'
    if 'act_and_mul'in n:return 'Activation'
    if 'store_kvcache'in n:return 'KV store'
    return 'Other GPU'

files=list(a.directory.glob('*.trace.json.gz'));assert len(files)==1
kernels=sorted((e for e in json.load(gzip.open(files[0],'rt'))['traceEvents']if e.get('cat')=='kernel'),key=lambda e:e['ts'])
gid=Counter(e['args'].get('graph id',0)for e in kernels).most_common(1)[0][0];assert gid
ge=[e for e in kernels if e['args'].get('graph id')==gid];first=ge[0]['args']['graph node id'];groups=[];current=[]
for e in ge:
    if e['args']['graph node id']==first and current:groups.append(current);current=[]
    current.append(e)
groups.append(current);assert len(groups)==127 and len({len(g)for g in groups})==1
head_nodes={next(e['args']['graph node id']for e in reversed(g)if category(e['name'])=='Body GEMMs')for g in groups};assert len(head_nodes)==1
normal=defaultdict(lambda:dict(count=0,ms=0))
normal_shapes=defaultdict(lambda:dict(count=0,ms=0))
for e in kernels:
    c='Head'if e['args'].get('graph node id')in head_nodes else category(e['name'])
    key=(c,tuple(e['args']['grid']),tuple(e['args']['block']))
    for bucket in [normal[c],normal_shapes[key]]:
        bucket['count']+=1/127;bucket['ms']+=e['dur']/127/1000
text=(a.directory/'nodes.csv').read_text();nc={}
for r in csv.DictReader(io.StringIO(text[text.index('"ID",'):])):
    item=nc.setdefault(int(r['ID']),dict(name=r['Kernel Name'],grid=tuple(map(int,re.findall(r'\d+',r['Grid Size']))),block=tuple(map(int,re.findall(r'\d+',r['Block Size'])))))
    item[r['Metric Name']]=float(r['Metric Value'].replace(',',''))
head_index=max(i for i,v in nc.items()if category(v['name'])=='Body GEMMs')
traffic=defaultdict(list);traffic_shapes=defaultdict(list)
for i,v in nc.items():
    c='Head'if i==head_index else category(v['name'])
    traffic[c].append(v);traffic_shapes[c,v['grid'],v['block']].append(v)
assert {c:len(v)for c,v in traffic.items()}=={c:round(v['count'])for c,v in normal.items()},'Class counts differ between CUPTI and NCU'

def joined(normal,traffic):
    reads=sum(v['dram__bytes_op_read.sum']for v in traffic)
    l2=sum(v['lts__t_sectors_op_read.sum']*32 for v in traffic)
    return dict(kernels=len(traffic),ms=normal['ms'],DRAM_read_GB=reads/1e9,DRAM_write_GB=sum(v['dram__bytes_op_write.sum']for v in traffic)/1e9,
        L2_read_GB=l2/1e9,DRAM_read_GBs=reads/normal['ms']/1e6,L2_read_GBs=l2/normal['ms']/1e6,
        read_floor_ms_at_1704_9_GBs=reads/1704.9/1e6,excess_ms=normal['ms']-reads/1704.9/1e6)
rows=[dict(kernel_class=c,**joined(v,traffic[c]))for c,v in normal.items()]
shape_rows=[];unmatched=[]
for key,values in traffic_shapes.items():
    c,grid,block=key;n=normal_shapes.get(key)
    if not n or round(n['count'])!=len(values):unmatched.append(dict(kernel_class=c,grid=grid,block=block));continue
    row=dict(kernel_class=c,grid=grid,block=block,**joined(n,values))
    row.update(mean_read_bytes_per_dispatch=sum(v['dram__bytes_op_read.sum']for v in values)/len(values),min_read_bytes_per_dispatch=min(v['dram__bytes_op_read.sum']for v in values),max_read_bytes_per_dispatch=max(v['dram__bytes_op_read.sum']for v in values),mean_us_per_dispatch=n['ms']*1000/len(values))
    shape_rows.append(row)
gap=overlap=0
for group in groups:
    end=group[0]['ts'];union=0
    for e in group:union+=max(0,e['ts']+e['dur']-max(end,e['ts']));end=max(end,e['ts']+e['dur'])
    gap+=(end-group[0]['ts']-union)/127/1000
    overlap+=(sum(e['dur']for e in group)-union)/127/1000
active=sum(v['ms']for v in rows);floor=sum(v['read_floor_ms_at_1704_9_GBs']for v in rows)
result=dict(batch=a.batch,normal_steps=127,graph_nodes=len(groups[0]),table=rows,by_class_and_geometry=shape_rows,unmatched_geometries=unmatched,
    GPU_active_ms=active,graph_gap_ms=gap,graph_overlap_ms=overlap,GPU_plus_graph_gap_ms=active+gap-overlap,
    read_floor_ms_at_1704_9_GBs=floor,excess_ms=active+gap-overlap-floor,
    boundary='Diagnostic shared plan-v2 small guest, tuned SGLang0.5.23 Qwen3-0.6B BF16 128/128 decode; CUPTI contexts129..255; separate NCU context193/application replay/cache-control none. No TCP/new token gate. Geometry rows aggregate matching class/grid/block, not necessarily identical input sizes; min/max reads retained.',
    limits='Excess over a DRAM-only floor is an arithmetic budget, not a causal attribution. L2 hits still cost time. Cannot separate TLB, cache invalidation, CTA ramp, compute or serialization. NCU durations are excluded. No model or OS speedup claimed.')
(a.directory/'accounting.json').write_text(json.dumps(result,indent=2)+'\n')
for row in rows:print(json.dumps(row))
print('GPU_BUDGET',json.dumps({k:result[k]for k in ['batch','graph_nodes','GPU_plus_graph_gap_ms','read_floor_ms_at_1704_9_GBs','excess_ms','unmatched_geometries']}))
