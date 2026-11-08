#!/usr/bin/env python3
"""Summarize measured Kineto CUDA intervals. Trace overhead is not baseline latency."""
import argparse
import gzip
import json
from pathlib import Path

def union(intervals):
    end = float('-inf'); total = 0
    for a,b in sorted(intervals):
        total += max(0, b-max(a,end)); end=max(end,b)
    return total

def clipped(events, category, begin, end):
    return [{**e,'ts':max(begin,e['ts']),'dur':min(end,e['ts']+e['dur'])-max(begin,e['ts'])}
            for e in events if e.get('cat') in category and e.get('dur',0)>0
            and e['ts']<end and e['ts']+e['dur']>begin]

p=argparse.ArgumentParser()
p.add_argument('trace',type=Path)
p.add_argument('--steps',type=int,required=True)
p.add_argument('--out',type=Path,required=True)
a=p.parse_args()
op=gzip.open if a.trace.suffix=='.gz' else open
with op(a.trace,'rt') as f: events=json.load(f)['traceEvents']
gpu=[e for e in events if e.get('cat') in ('kernel','gpu_memcpy','gpu_memset') and e.get('dur',0)>0]
if not gpu:
    a.out.write_text(json.dumps(dict(available=False, reason='No GPU activities in this capture',
                                    source=str(a.trace)), indent=2) + '\n')
    raise SystemExit(0)
begin=min(e['ts'] for e in gpu); end=max(e['ts']+e['dur'] for e in gpu)
duration=end-begin
api=clipped(events,('cuda_runtime','cuda_driver'),begin,end)
kernels=[e for e in gpu if e.get('cat')=='kernel']
copies=[e for e in gpu if e.get('cat')=='gpu_memcpy']
busy=union([(e['ts'],e['ts']+e['dur']) for e in gpu])
launch=[e for e in api if 'launch' in e.get('name','').lower()]
cpu=clipped(events,('cpu_op',),begin,end)
groups={}
for e in kernels:
    name=e['name']; g=groups.setdefault(name,{'calls':0,'sum_us':0})
    g['calls']+=1;g['sum_us']+=e['dur']
out={'trace_path':str(a.trace),
     'analysis_script':str(Path(__file__)),'steps':a.steps,
     'boundary':'first through last GPU activity in supplied trace; instrumented; includes prefill unless separately captured',
     'cpu_api_interval_policy':'all intersecting intervals, clipped at both ends of GPU activity span',
     'gpu_span_us':duration,'span_us_per_step':duration/a.steps,
     'gpu_busy_fraction':busy/duration,'gpu_union_us_per_step':busy/a.steps,'gpu_gaps_us_per_step':(duration-busy)/a.steps,
     'kernel_count':len(kernels),'kernel_calls_per_step':len(kernels)/a.steps,
     'launch_api_count':len(launch),'launch_api_sum_us_per_step':sum(e['dur'] for e in launch)/a.steps,
     'cuda_api_union_us_per_step':union([(e['ts'],e['ts']+e['dur']) for e in api])/a.steps,
     'framework_cpu_union_us_per_step':union([(max(begin,e['ts']),min(end,e['ts']+e['dur'])) for e in cpu])/a.steps,
     'copy_count':len(copies),'copy_sum_us_per_step':sum(e['dur'] for e in copies)/a.steps,
     'dram_bytes_per_step':None,'dram_note':'Kineto does not measure DRAM transactions; GB202 uses ncu dram__bytes_op_read.sum/ dram__bytes_op_write.sum',
     'overlap_note':'CPU, CUDA API and GPU spans overlap; never add them as a time partition',
     'kernels':dict(sorted(groups.items(),key=lambda x:-x[1]['sum_us']))}
# SGLang's GPU-side step annotations identify decode independently of prefill.
# Use their enclosing device-time window, keeping gaps between decode steps.
# These are GPU boundaries, not end-to-end request or CPU scheduler intervals.
out['annotated_phases']={}
for phase in ('EXTEND','DECODE'):
    marks=[e for e in events if e.get('cat')=='gpu_user_annotation' and e.get('name','').startswith(f'step[{phase} ')]
    if not marks:continue
    left=min(e['ts'] for e in marks);right=max(e['ts']+e['dur'] for e in marks)
    selected=[e for e in gpu if e['ts']<right and e['ts']+e['dur']>left]
    active=union([(max(left,e['ts']),min(right,e['ts']+e['dur'])) for e in selected])
    span=right-left;n=len(marks)
    ids={e.get('args',{}).get('External id') for e in marks}
    hostmarks=[e for e in events if e.get('cat')=='user_annotation' and e.get('args',{}).get('External id') in ids]
    phasekernels={}
    for e in selected:
        if e.get('cat')!='kernel':continue
        item=phasekernels.setdefault(e['name'],{'calls':0,'sum_us':0})
        item['calls']+=1
        item['sum_us']+=min(right,e['ts']+e['dur'])-max(left,e['ts'])
    out['annotated_phases'][phase.lower()]={
        'boundary':'first through last GPU step annotation; includes inter-step gaps, excludes outer request transport',
        'annotation_names':sorted({e['name'] for e in marks}),'steps':n,
        'gpu_span_us':span,'span_us_per_step':span/n,
        'gpu_union_us_per_step':active/n,'gpu_gaps_us_per_step':(span-active)/n,
        'gpu_busy_fraction':active/span,
        'kernel_calls_per_step':sum(e.get('cat')=='kernel' for e in selected)/n,
        'copy_sum_us_per_step':sum(min(right,e['ts']+e['dur'])-max(left,e['ts']) for e in selected if e.get('cat')=='gpu_memcpy')/n,
        'host_step_annotation_sum_us_per_step':sum(e['dur'] for e in hostmarks)/n,
        'host_annotation_note':'CPU dispatch annotation duration, overlaps GPU activity; not all host work',
        'kernels':dict(sorted(phasekernels.items(),key=lambda x:-x[1]['sum_us']))}
a.out.write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({k:({phase:{x:y for x,y in values.items() if x!='kernels'} for phase,values in v.items()} if k=='annotated_phases' else v) for k,v in out.items() if k!='kernels'},indent=2))
