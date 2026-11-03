"""Decode GPU activity, idle gaps and launch APIs in an ordinary Kineto trace."""
import argparse
import collections
import gzip
import json
import statistics
from pathlib import Path

p=argparse.ArgumentParser()
p.add_argument('trace',type=Path)
p.add_argument('--out',type=Path,required=True)
a=p.parse_args()
events=json.load(gzip.open(a.trace,'rt')if a.trace.suffix=='.gz'else a.trace.open())['traceEvents']
kernels=sorted((e for e in events if e.get('cat')=='kernel'),key=lambda e:e['ts'])
markers=[e for e in kernels if 'get_num_kv_splits' in e['name']]
key=lambda e:(e['name'],tuple(e.get('args',{}).get('grid',[])))
marker=collections.Counter(map(key,markers)).most_common(1)[0][0]
starts=[e['ts']for e in markers if key(e)==marker][-31:]
assert len(starts)==31,(len(starts),marker)
active=[];interval=[];classes=collections.Counter()
for lo,hi in zip(starts,starts[1:]):
    end=lo;union=0
    for e in kernels:
        begin=max(lo,e['ts']);stop=min(hi,e['ts']+e['dur'])
        if begin>=stop:continue
        union+=max(0,stop-max(end,begin));end=max(end,stop)
        classes[e['name']]+=(stop-begin)/1000/30
    active.append(union/1000);interval.append((hi-lo)/1000)
apis=collections.Counter()
for e in events:
    if e.get('cat') not in ('cuda_runtime','cuda_driver'):continue
    if e.get('ts',0)+e.get('dur',0)<=starts[0]or e.get('ts',0)>=starts[-1]:continue
    if 'Launch' in e['name']:apis[e['name']]+=1/30
report={'decode_intervals':30,'median_interval_ms':statistics.median(interval),
        'mean_interval_ms':statistics.mean(interval),'mean_gpu_active_ms':statistics.mean(active),
        'mean_gpu_idle_ms':statistics.mean(x-y for x,y in zip(interval,active)),
        'launch_apis_per_step':dict(apis),
        'top_kernel_ms':sorted(((v,k)for k,v in classes.items()),reverse=True)[:12],
        'limits':'Sampled GPU timeline, not unprofiled latency or isolated OS cost.'}
a.out.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items()if k!='top_kernel_ms'}))
