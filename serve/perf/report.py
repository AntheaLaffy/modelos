#!/usr/bin/env python3
"""Consolidate real cells; keep failed attempts and unlike boundaries explicit."""
import json
from pathlib import Path
import statistics

root=Path(__file__).resolve().parents[2]/'docs/perf/results'
runs=[];cells=[]
for path in sorted(root.glob('*/manifest.json')):
    manifest=json.loads(path.read_text())
    envfile=path.parent/'environment.json'
    env=json.loads(envfile.read_text()) if envfile.exists() else {}
    commandfile=path.parent/'server-command.json'
    command=json.loads(commandfile.read_text()) if commandfile.exists() else None
    run={'run':path.parent.name,'pass':manifest['pass'],'gpu_stop':manifest['gpu_stop'],
         'backend':manifest['backend'],'machine':manifest['machine'],
         'date_utc':manifest['date_utc'],'versions':env.get('versions'), 'command':command}
    run['qualification']='harness completed' if run['pass'] else 'failed/superseded attempt'
    run['eligible_for_serving_comparison']=run['pass'] and run['backend'] in ('vllm','sglang','trtllm')
    if run['backend']=='ncu':
        counter=path.parent/'ncu-summary.json'
        run['qualification']='DRAM counters measured' if counter.exists() and json.loads(counter.read_text())['pass'] else 'DRAM counters unqualified'
    correctness=path.parent/'correctness.json'
    if correctness.exists():
        c=json.loads(correctness.read_text())
        run['fp32_golden_equal']=c['all_equal']
        run['hf_bf16_equal']=c.get('all_equal_hf_bf16')
        run['qualification']='custom kernel numeric checks PASS' if c.get('all_equal_hf_bf16',c['all_equal']) else 'custom kernel numeric checks FAILED'
    runs.append(run)
    metrics=path.parent/'metrics.json'
    if not metrics.exists():continue
    requests={}
    raw=Path(manifest['raw'])/'requests.jsonl'
    if raw.exists():
        for line in raw.open():
            record=json.loads(line);requests[record['row']]=record['requests']
    groups={}
    for index,row in enumerate(json.loads(metrics.read_text())):
        energy_qualified='sample_first_monotonic' in row.get('energy',{})
        run['energy_qualified']=run.get('energy_qualified',True) and energy_qualified
        if not energy_qualified: row['tokens_per_board_joule']=None
        if index in requests:
            records=requests[index]
            passed=sum(r['output_tokens'] for r in records if r['slo_pass'])
            unknown=sum(r['output_tokens'] or 0 for r in records if not r['error'] and not r['exact_single_token_events'] and r['ttft_seconds'] is not None and r['ttft_seconds']<=1)
            row['goodput_lower_bound_tokens_per_second']=passed/row['elapsed_seconds']
            row['goodput_upper_bound_tokens_per_second']=(passed+unknown)/row['elapsed_seconds']
        key=(row['prompt_tokens'],row['requested_output_tokens'],row.get('batch'),row.get('offered_requests_per_second'))
        groups.setdefault(key,[]).append(row)
    for (prompt,output,batch,rate),rows in groups.items():
        cell={'run':run['run'],'run_pass':run['pass'],'backend':run['backend'],'prompt_tokens':prompt,
              'output_tokens':output,'batch':batch,'offered_rps':rate,'repeats':len(rows),'versions':run['versions'],
              'eligible_for_serving_comparison':run['eligible_for_serving_comparison'],
              'measurement_boundary':manifest['boundary']}
        for field in ['tokens_per_second','slo_goodput_tokens_per_second','ttft_p50_seconds','ttft_p99_seconds',
                      'ttft_seconds','itl_p50_seconds','itl_p99_seconds','tokens_per_board_joule',
                      'server_cpu_seconds_per_output_token','cpu_seconds_per_output_token']:
            values=[r[field] for r in rows if r.get(field) is not None]
            cell[field]=statistics.median(values) if len(values)==len(rows) else None
        for field in ['goodput_lower_bound_tokens_per_second','goodput_upper_bound_tokens_per_second']:
            values=[r[field] for r in rows if field in r]
            cell[field]=statistics.median(values) if len(values)==len(rows) else None
        util=[r['energy']['nvml_gpu_util_mean_percent'] for r in rows if r.get('energy',{}).get('nvml_gpu_util_mean_percent') is not None]
        cell['nvml_gpu_util_mean_percent']=statistics.median(util) if len(util)==len(rows) else None
        cell['gpu_busy_fraction']=None
        if cell['ttft_p50_seconds'] is None and all('ttft_seconds' in r for r in rows):
            cell['ttft_p50_seconds']=statistics.median(r['ttft_seconds'] for r in rows)
            cell['ttft_p99_seconds']=max(r['ttft_seconds'] for r in rows)
        cell['quantile_aggregation']='median of per-repeat quantiles; not a pooled P99'
        cell['errors']=sum(r.get('errors',0) for r in rows)
        cell['exact_itl_requests']=sum(r.get('exact_itl_requests',0) for r in rows)
        cells.append(cell)
(root/'summary.json').write_text(json.dumps({'runs':runs,'cells':cells},indent=2)+'\n')
lines=['# Recorded runs','', 'Machine: g485 RTX 5090 VFIO. Dates and complete versions are in each run manifest/environment.',
       'This is an evidence index; a passing harness process is not a correctness or 1.3x acceptance claim.','',
       '| Run (UTC) | Engine | Process completed | Qualification | GPU stop |','| --- | --- | --- | --- | --- |']
for r in runs:
    lines.append(f"| [{r['run']}]({r['run']}/manifest.json) | {r['backend']} | {r['pass']} | {r['qualification']} | {r['gpu_stop']} |")
lines+=['','Small result JSON/console files are retained here. Large traces, request-level output and caches remain outside Git at each manifest\'s `raw` path.',
        'Failed bootstrap trials are superseded by successful runs, when available; they are not zero-throughput measurements.','']
(root/'README.md').write_text('\n'.join(lines))
matrix=['# Full measured matrix','',
        'Every table: g485 RTX 5090 VFIO, 2026-11-01 UTC. Fixed-batch cells summarize three repeats; open-loop cells have one finite arrival train. Quantiles are medians of per-repeat quantiles, except direct TTFT P99 is the maximum of three observations. Unknown means unobservable, not zero. NVML utilization is coarse activity, not SM occupancy or exact GPU busy fraction.',
        'Goodput ranges are lower/upper bounds from actual request streams when bundled tokens prevent exact ITL. These are not statistical confidence intervals. Raw command/environment links identify every configuration. A completed process does not qualify custom-kernel numerics.','']
def fmt(v,scale=1):return 'unknown' if v is None else f'{v*scale:.3f}'
for run in runs:
    selected=[c for c in cells if c['run']==run['run']]
    if not selected:continue
    versions=run['versions'] or {}
    version=versions.get({'vllm':'vllm','sglang':'sglang','trtllm':'tensorrt_llm'}.get(run['backend'],'torch'))
    command='server-command.json' if run['command'] else 'manifest.json'
    matrix += [f"## {run['run']} / {run['backend']} {version}", '',
               f"g485 RTX 5090, {run['date_utc']}; Torch {versions.get('torch')}, Transformers {versions.get('transformers')}. {run['qualification']}. Energy qualified: {run.get('energy_qualified')}. [Command]({run['run']}/{command}), [environment]({run['run']}/environment.json).",'',
               '| Input/output | Batch or offered rps | Output t/s | TTFT P50/P99 ms | ITL P50/P99 ms | SLO goodput t/s | NVML activity % | CPU ms/output token | Output tokens/board J |',
               '| --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: |']
    for c in selected:
        slo=fmt(c['slo_goodput_tokens_per_second'])
        if c['slo_goodput_tokens_per_second'] is None and c['goodput_lower_bound_tokens_per_second'] is not None:
            slo=f"unknown [{fmt(c['goodput_lower_bound_tokens_per_second'])}, {fmt(c['goodput_upper_bound_tokens_per_second'])}]"
        cpu=c['server_cpu_seconds_per_output_token'] if c['server_cpu_seconds_per_output_token'] is not None else c['cpu_seconds_per_output_token']
        load=f"B{c['batch']}" if c['batch'] is not None else f"{c['offered_rps']} rps"
        matrix.append(f"| {c['prompt_tokens']}/{c['output_tokens']} | {load} | {fmt(c['tokens_per_second'])} | {fmt(c['ttft_p50_seconds'],1000)} / {fmt(c['ttft_p99_seconds'],1000)} | {fmt(c['itl_p50_seconds'],1000)} / {fmt(c['itl_p99_seconds'],1000)} | {slo} | {fmt(c['nvml_gpu_util_mean_percent'])} | {fmt(cpu,1000)} | {fmt(c['tokens_per_board_joule'])} |")
    matrix.append('')
(root/'matrix.md').write_text('\n'.join(matrix))
print(json.dumps({'runs':len(runs),'completed':sum(r['pass'] for r in runs),'measured_cells':len(cells)}))
