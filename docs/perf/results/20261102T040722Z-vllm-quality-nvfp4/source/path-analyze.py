#!/usr/bin/env python3
"""Clip whole-path Kineto observations to measured client batch boundaries.

Layer observations overlap; only the GPU/non-GPU wall split is a partition.
In particular a CUDA launch's CPU duration is not its critical-path cost.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re


def union(items):
    end=float('-inf');total=0
    for a,b in sorted(items):total+=max(0,b-max(a,end));end=max(end,b)
    return total


def observe(paths,begin_ns,end_ns):
    groups={k:[] for k in ('kernel','copy','launch','scheduling','request_path','allocation','cpu')}
    kernels={};copies={};allocations=[];files=[];annotations=[];elementwise=[];clipped_copies=0
    for path in paths:
        p=Path(path);op=gzip.open if p.suffix=='.gz' else open
        with op(p,'rt') as f:data=json.load(f)
        base=data.get('baseTimeNanoseconds')
        assert base is not None,'Cannot align profiler to client realtime without baseTimeNanoseconds'
        files.append({'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'baseTimeNanoseconds':base})
        for e in data['traceEvents']:
            cat=e.get('cat','');name=e.get('name','');dur=e.get('dur',0)
            start=int(round(e.get('ts',0)*1000))+base
            stop=start+int(round(dur*1000))
            if dur<=0 or start>=end_ns or stop<=begin_ns:continue
            a=(max(start,begin_ns)-begin_ns)/1000;b=(min(stop,end_ns)-begin_ns)/1000;span=b-a
            if cat=='kernel':
                groups['kernel'].append((a,b))
                k=kernels.setdefault(name,{'calls':0,'sum_us':0});k['calls']+=1;k['sum_us']+=span
                if re.search(r'rms|norm|silu|rotary|rope|swiglu|activation|store_kv',name,re.I):elementwise.append((a,b))
            elif cat in ('gpu_memcpy','gpu_memset'):
                groups['copy'].append((a,b));k=copies.setdefault(name,{'calls':0,'sum_us':0,'bytes':0,'byte_observations':0})
                k['calls']+=1;k['sum_us']+=span
                size=e.get('args',{}).get('bytes',e.get('args',{}).get('Bytes'))
                if start<begin_ns or stop>end_ns:
                    clipped_copies+=1;k['boundary_clipped_payload_bytes_upper_bound']=k.get('boundary_clipped_payload_bytes_upper_bound',0)+int(size or 0)
                elif size is not None:k['bytes']+=int(size);k['byte_observations']+=1
            elif cat in ('cuda_runtime','cuda_driver'):
                if 'launch' in name.lower():groups['launch'].append((a,b))
                if any(x in name.lower() for x in ('alloc','free','map','register')):groups['allocation'].append((a,b))
            elif cat in ('cpu_op','python_function','user_annotation'):
                groups['cpu'].append((a,b))
                if re.search(r'schedul|batch|process_requests|get_next',name,re.I):groups['scheduling'].append((a,b))
                if re.search(r'tokeniz|detoken|completion|recv_pyobj|send_pyobj|socket|serialize|json|stream',name,re.I):groups['request_path'].append((a,b))
                if re.search(r'alloc|empty|resize|free|zeros|pin_memory',name,re.I):groups['allocation'].append((a,b))
            if cat=='gpu_user_annotation':annotations.append({'name':name,'start_realtime_ns':start,'duration_us':dur})
        # Kineto memory events are instants: count them separately from duration.
        for e in data['traceEvents']:
            if e.get('name')!='[memory]':continue
            at=int(round(e.get('ts',0)*1000))+base
            if begin_ns<=at<end_ns:allocations.append(e.get('args',{}))
    wall=(end_ns-begin_ns)/1000;gpu=union(groups['kernel']+groups['copy']);kernel=union(groups['kernel']);copy=union(groups['copy']);fuse=union(elementwise)
    return {'client_window_us':wall,'layer_observed_union_us':{k:union(v) for k,v in groups.items()},
        'gpu_activity_union_us':gpu,'non_gpu_activity_wall_us':max(0,wall-gpu),
        'gpu_activity_fraction_of_client_window':gpu/wall,
        'kernel_fraction_of_client_window':kernel/wall,
        'all_kernel_deletion_ceiling':wall/(wall-kernel) if wall>kernel else None,
        'all_copy_deletion_ceiling':wall/(wall-copy) if wall>copy else None,
        'fusion_required_kernel_time_reduction_for_1_3x':(1-1/1.3)*wall/kernel if kernel else None,
        'elementwise_named_kernel_union_us':fuse,
        'elementwise_complete_deletion_ceiling':wall/(wall-fuse) if wall>fuse else None,
        'ideal_all_non_gpu_wall_deletion_ceiling':wall/gpu if gpu else None,
        'fusion_required_gpu_time_reduction_for_1_3x_at_fixed_non_gpu':(1-1/1.3)/(gpu/wall) if gpu else None,
        'fusion_required_gpu_time_reduction_after_zero_non_gpu':max(0,1-wall/(1.3*gpu)) if gpu else None,
        'kernels':dict(sorted(kernels.items(),key=lambda kv:-kv[1]['sum_us'])),
        'copies':copies,'boundary_clipped_copy_events':clipped_copies,
        'copy_byte_boundary':'bytes counts only complete events inside the client window; boundary-clipped payloads are separately recorded as an upper bound, never prorated by time',
        'allocation_event_count':len(allocations),
        'allocated_bytes_event_sum':sum(max(0,e.get('Bytes',0)) for e in allocations),
        'freed_bytes_event_sum':sum(max(0,-e.get('Bytes',0)) for e in allocations),
        'annotations':annotations,'trace_files':files,
        'attribution_limit':'Layer CPU/API unions overlap GPU and each other; name-selected annotations are coverage, not exclusive causal time. Uncovered wall includes uninstrumented scheduling, IPC, TCP, Python, polling and OS work; never assign it all to one layer.'}


def main():
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);a=p.parse_args()
    profiles=json.loads((a.run/'path-profiles.json').read_text());out=[]
    for item in profiles:
        row={k:item[k] for k in ('shape','batch','started_status')}
        if item.get('traces'):
            row.update(observe(item['traces'],item['client_start_realtime_ns'],item['client_end_realtime_ns']))
            for k in ('minor_faults','major_faults','voluntary_context_switches','involuntary_context_switches'):
                row[k+'_delta']=item['after'][k]-item['before'][k]
            row['errors']=sum(bool(r['error']) for r in item['requests'])
        out.append(row)
    result={'machine':'g485 / modelos-vfio / RTX 5090 VFIO','environment':json.loads((a.run/'environment.json').read_text()),
        'manifest_date':json.loads((a.run/'manifest.json').read_text())['date_utc'],
        'analysis_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'boundary':'Instrumented client batch, one fresh prompt cohort; tokenization excluded. Compare latency against separate uninstrumented repeats.',
        'profiles':out}
    (a.run/'path-decomposition.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps([{k:v for k,v in row.items() if k not in ('kernels','annotations','trace_files')} for row in out]))

if __name__=='__main__':main()
