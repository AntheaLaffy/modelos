#!/usr/bin/env python3
"""Whole-client-window Nsight analysis, normalized to the guest UNIX clock."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess

def union(items):
    end=-1;value=0
    for a,b in sorted(items):value+=max(0,b-max(a,end));end=max(end,b)
    return value

def main():
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);a=p.parse_args()
    manifest=json.loads((a.run/'manifest.json').read_text());raw=Path(manifest['raw']);backend=manifest['backend']
    report=raw/(backend+'-nsys.nsys-rep')
    normalized=raw/(backend+'-nsys-normalized.sqlite')
    nsysroot=Path('/tmp/modelos-perf/nsys/opt/nvidia/nsight-systems/2026.3.2')
    env=dict(os.environ,PATH=str(nsysroot/'host-linux-x64')+':'+os.environ['PATH'],QT_QPA_PLATFORM='offscreen')
    if not report.exists():
        captures=list((raw/'nsys-temp').rglob('*.qdstrm'))
        assert len(captures)==1,'No unique retained Nsight raw capture; do not report zero GPU work'
        cmd=[str(nsysroot/'target-linux-x64/nsys'),'import','-f','-i',str(captures[0]),'-o',str(report)]
        result=subprocess.run(cmd,env=env,capture_output=True,text=True)
        receipt={'command':cmd,'returncode':result.returncode,'raw_sha256':hashlib.sha256(captures[0].read_bytes()).hexdigest(),
            'stdout':result.stdout[-3000:],'stderr':result.stderr[-3000:],
            'boundary':'CPU-only postprocessing of the retained capture after healthy guest teardown; original run/guest conversion failure remains unchanged'}
        (a.run/'nsys-host-import.json').write_text(json.dumps(receipt,indent=2)+'\n')
        assert result.returncode==0 and report.exists(),'Raw capture import failed; not a qualified profile'
    cmd=[str(nsysroot/'target-linux-x64/nsys'),'export','--type=sqlite','--ts-normalize=true',
         '--force-overwrite=true','--output',str(normalized),str(report)]
    result=subprocess.run(cmd,env=env,capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    db=sqlite3.connect(normalized);db.row_factory=sqlite3.Row
    tables={r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    strings=dict(db.execute('SELECT id,value FROM StringIds'))
    session=dict(db.execute('SELECT * FROM TARGET_INFO_SESSION_START_TIME').fetchone())
    owners={r[0] for r in db.execute('SELECT DISTINCT globalPid FROM CUPTI_ACTIVITY_KIND_KERNEL')}
    diagnostics=[dict(r) for r in db.execute('SELECT * FROM DIAGNOSTIC_EVENT WHERE severity>1') if r['globalPid'] in owners]
    incomplete=any('Not all CUDA events' in r['text'] for r in diagnostics)
    records=json.loads((a.run/'path-profiles.json').read_text()) if (a.run/'path-profiles.json').exists() else []
    if backend=='resident':
        for path in sorted(a.run.glob('*-16-b*-*.json')):
            r=json.loads(path.read_text())
            records.append({'shape':r['shape'],'batch':r['batch'],'row':len(records),
                'cache':r['cache'],'case_file':path.name,
                'client_start_realtime_ns':r['traffic_start_realtime_ns'],
                'client_end_realtime_ns':r['traffic_end_realtime_ns']})
    if not records:
        for i,r in enumerate(json.loads((a.run/'metrics.json').read_text())):
            prompt=r.get('prompt_tokens')
            if backend=='oominf':
                counts={x['usage']['prompt_tokens'] for x in r['requests']}
                assert len(counts)==1,'Heterogeneous Flash prompts need range labels'
                prompt=counts.pop()
            if 'traffic_start_realtime_ns' in r:records.append({'shape':[prompt,r.get('requested_output_tokens',r.get('max_output_tokens'))],
                'batch':r['batch'],'row':i,'client_start_realtime_ns':r['traffic_start_realtime_ns'],
                'client_end_realtime_ns':r['traffic_end_realtime_ns']})
    out=[]
    for item in records:
        if 'client_start_realtime_ns' not in item:continue
        begin=item['client_start_realtime_ns'];end=item['client_end_realtime_ns'];wall=end-begin
        intervals={k:[] for k in ['kernel','copy','launch','allocation','osrt','cuda_api','copy_api']};kernels={};copies={};apis={};osrt={};elementwise=[];clipped_copies=0;memory_kinds={}
        for table in ['CUPTI_ACTIVITY_KIND_KERNEL','CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL','CUPTI_ACTIVITY_KIND_MEMCPY',
                      'CUPTI_ACTIVITY_KIND_MEMSET','CUPTI_ACTIVITY_KIND_RUNTIME','CUPTI_ACTIVITY_KIND_DRIVER','OSRT_API']:
            if table not in tables:continue
            for event in db.execute('SELECT * FROM '+table+' WHERE start < ? AND end > ?',(end,begin)):
                e=dict(event);left=max(begin,e['start']);right=min(end,e['end']);duration=right-left
                assert duration>0
                if table in ('CUPTI_ACTIVITY_KIND_KERNEL','CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL'):
                    name=strings.get(e.get('demangledName',e.get('shortName',e.get('nameId'))),'unknown')
                    intervals['kernel'].append((left,right));k=kernels.setdefault(name,{'calls':0,'sum_ns':0});k['calls']+=1;k['sum_ns']+=duration
                    if re.search(r'rms|norm|silu|rotary|rope|swiglu|activation|store_kv',name,re.I):elementwise.append((left,right))
                elif table in ('CUPTI_ACTIVITY_KIND_MEMCPY','CUPTI_ACTIVITY_KIND_MEMSET'):
                    intervals['copy'].append((left,right));name='memset' if table.endswith('MEMSET') else str(e.get('copyKind','unknown'))
                    k=copies.setdefault(name,{'calls':0,'sum_ns':0,'bytes':0});k['calls']+=1;k['sum_ns']+=duration
                    kind=str(e.get('srcKind','unknown'))+'->'+str(e.get('dstKind','unknown'))
                    mk=memory_kinds.setdefault(kind,{'calls':0,'fully_contained_bytes':0});mk['calls']+=1
                    if e['start']>=begin and e['end']<=end:mk['fully_contained_bytes']+=e.get('bytes',0)
                    if e['start']<begin or e['end']>end:
                        clipped_copies+=1;k['boundary_clipped_payload_bytes_upper_bound']=k.get('boundary_clipped_payload_bytes_upper_bound',0)+e.get('bytes',0)
                    else:k['bytes']+=e.get('bytes',0)
                elif table=='OSRT_API':
                    name=strings.get(e['nameId'],'unknown');intervals['osrt'].append((left,right))
                    k=osrt.setdefault(name,{'calls':0,'sum_ns':0});k['calls']+=1;k['sum_ns']+=duration
                else:
                    name=strings.get(e['nameId'],'unknown');k=apis.setdefault(name,{'calls':0,'sum_ns':0});k['calls']+=1;k['sum_ns']+=duration
                    intervals['cuda_api'].append((left,right))
                    if 'memcpy' in name.lower():intervals['copy_api'].append((left,right))
                    if 'launch' in name.lower():intervals['launch'].append((left,right))
                    if any(x in name.lower() for x in ('alloc','free','map','register','memcreate','memrelease','addressreserve')):intervals['allocation'].append((left,right))
        active=union(intervals['kernel']+intervals['copy']);kernel=union(intervals['kernel']);copy=union(intervals['copy']);fused=union(elementwise)
        assert active>0,'No CUDA events in client window: clock alignment or capture failed'
        first_gpu=min(x[0] for x in intervals['kernel']+intervals['copy'])
        last_gpu=max(x[1] for x in intervals['kernel']+intervals['copy'])
        row={k:item[k] for k in ['shape','batch','row','cache','case_file'] if k in item}
        row.update(device_attribution_qualified=not incomplete,
            device_attribution_status='diagnostic observations only; CUDA completeness warning invalidates idle/fusion inference' if incomplete else 'no incomplete-CUDA warning; subject to profiler perturbation and stated tool limits',
            client_window_ns=wall,layer_observed_union_ns={k:union(v) for k,v in intervals.items()},
            gpu_activity_union_ns=active,gpu_fraction=active/wall,kernel_fraction=kernel/wall,
            copy_api_while_gpu_inactive_ns=union(intervals['kernel']+intervals['copy']+intervals['copy_api'])-active,
            cuda_api_while_gpu_inactive_ns=union(intervals['kernel']+intervals['copy']+intervals['cuda_api'])-active,
            copy_memory_kind_pairs=memory_kinds,
            exclusive_wall_partition_ns={'before_first_gpu':first_gpu-begin,'gpu_kernel':kernel,
                'gpu_copy_without_kernel':active-kernel,'gaps_inside_gpu_span':last_gpu-first_gpu-active,'after_last_gpu':end-last_gpu},
            all_kernel_deletion_ceiling=wall/(wall-kernel) if wall>kernel else None,
            all_copy_deletion_ceiling=wall/(wall-copy) if wall>copy else None,
            fusion_required_kernel_reduction_for_1_3x=(1-1/1.3)*wall/kernel if kernel else None,
            elementwise_named_kernel_union_ns=fused,elementwise_complete_deletion_ceiling=wall/(wall-fused) if wall>fused else None,
            kernels=dict(sorted(kernels.items(),key=lambda kv:-kv[1]['sum_ns'])),copies=copies,boundary_clipped_copy_events=clipped_copies,
            cuda_apis=dict(sorted(apis.items(),key=lambda kv:-kv[1]['sum_ns'])),osrt=dict(sorted(osrt.items(),key=lambda kv:-kv[1]['sum_ns'])))
        before=item.get('engine_metrics_before');after=item.get('engine_metrics_after')
        if before and after:
            delta={k:v-before['values'].get(k,0) for k,v in after['values'].items()}
            n=len(item['requests']);means={};counts={}
            for key,value in delta.items():
                if not key.endswith('_sum'):continue
                name=key[:-4];count=delta.get(name+'_count',0);counts[name]=count
                if abs(count-n)<1e-6:means[name]=value/count
            client_mean=sum(r['done']-r['sent'] for r in item['requests'])/n
            row.update(engine_metric_deltas=delta,engine_metric_counts=counts,engine_mean_seconds_with_exact_cohort_count=means,
                client_request_mean_seconds=client_mean,engine_metric_note='Only means with histogram count delta exactly equal to request count are admitted; native histogram boundaries differ by engine. No per-request distribution is inferred from sums.')
        out.append(row)
    enums={}
    if 'ENUM_CUDA_MEMCPY_OPER' in tables:enums=dict(db.execute('SELECT id,label FROM ENUM_CUDA_MEMCPY_OPER'))
    receipt={'machine':manifest['machine'],'date_utc':manifest['date_utc'],'backend':backend,'profile_tool':'Nsight Systems 2026.3.2.476',
        'report_sha256':hashlib.sha256(report.read_bytes()).hexdigest(),'sqlite_sha256':hashlib.sha256(normalized.read_bytes()).hexdigest(),
        'analysis_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'normalization_command':cmd,
        'session':session,'memcpy_kind_labels':enums,'cohorts':out,'gpu_owner_diagnostics':diagnostics,
        'cuda_event_completeness':'unverified: tool warns of incomplete CUDA events in GPU-owning process' if incomplete else 'no incomplete-CUDA warning for GPU-owning process; events remain subject to tool limits',
        'boundary':'CUPTI/OSRT intervals intersecting same-guest client realtime endpoints, clipped at both ends. Explicit UTC export, no host/guest clock subtraction.',
        'limits':'CPU/API/OSRT waits overlap GPU and each other; OSRT blocking waits are not CPU execution or exclusive request-path cost. CUDA kernel duration includes memory stalls. PCIe UVA accesses are not memcpy events.'}
    (a.run/'nsys-decomposition.json').write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
    print(json.dumps([{k:v for k,v in r.items() if k not in ('kernels','cuda_apis','osrt')} for r in out]))

if __name__=='__main__':main()
