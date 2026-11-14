#!/usr/bin/env python3
"""Consolidate real cells; keep failed attempts and unlike boundaries explicit."""
import json
import hashlib
from pathlib import Path
import statistics
import time
from metrics import CONTRACT, contract_metrics

root=Path(__file__).resolve().parents[2]/'docs/perf/results'
runs=[];cells=[]
for path in sorted(root.glob('*/manifest.json')):
    manifest=json.loads(path.read_text())
    # Native TCP, whole-path, offload, prefill and quality cohorts have their
    # own schemas/boundaries. Never mix them into the resident BF16 baseline.
    if manifest.get('suite','baseline')!='baseline' or manifest.get('precision','bf16')!='bf16' or 'backend' not in manifest:continue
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
    original_rows=json.loads(metrics.read_text())
    corrected=path.parent/'corrected-metrics.json'
    metrics_hash=hashlib.sha256(metrics.read_bytes()).hexdigest()
    if requests:
        corrected_rows=[]
        for index,row in enumerate(original_rows):
            if index not in requests:raise RuntimeError(f'Missing raw request row: {run["run"]}/{index}')
            updated=dict(row)
            updated.update(contract_metrics(requests[index],row['elapsed_seconds'],row['requested_output_tokens'],row.get('offered_requests_per_second')))
            updated['drain_inclusive_output_tokens_per_second']=row['tokens_per_second']
            updated['energy_qualified']='sample_first_monotonic' in row.get('energy',{})
            if not updated['energy_qualified']:updated['tokens_per_board_joule']=None
            corrected_rows.append(updated)
        record={'metric_contract':CONTRACT,'measurement_date_utc':manifest['date_utc'],
            'analysis_date_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
            'original_metrics_sha256':metrics_hash,'raw_requests_path':str(raw),
            'raw_requests_sha256':hashlib.sha256(raw.read_bytes()).hexdigest(),
            'analysis_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),Path(__file__).with_name('metrics.py')]},
            'unused_raw_request_rows':sorted(set(requests)-set(range(len(original_rows)))),
            'rows':corrected_rows}
        if corrected.exists():
            previous=json.loads(corrected.read_text())
            if all(previous.get(k)==v for k,v in record.items() if k!='analysis_date_utc'):
                record['analysis_date_utc']=previous['analysis_date_utc']
        encoded=json.dumps(record,indent=2,allow_nan=False)+'\n'
        if not corrected.exists() or corrected.read_text()!=encoded:
            temporary=corrected.with_suffix('.tmp');temporary.write_text(encoded);temporary.replace(corrected)
        measured_rows=corrected_rows
        run['metric_contract']=CONTRACT
    elif corrected.exists():
        record=json.loads(corrected.read_text())
        assert record['metric_contract']==CONTRACT and record['original_metrics_sha256']==metrics_hash
        measured_rows=record['rows'];run['metric_contract']=CONTRACT
    else:
        measured_rows=original_rows
        run['metric_contract']='direct-ID reference' if run['backend'] not in ('vllm','sglang','trtllm') else 'legacy metrics; raw request evidence unavailable'
    groups={}
    for index,row in enumerate(measured_rows):
        if row.get('host_qemu_window_seconds') is not None:
            row['host_qemu_window_excess_seconds']=row['host_qemu_window_seconds']-row['elapsed_seconds']
            row['host_qemu_roundtrip_max_seconds']=max(row[k]['guest_round_trip_seconds'] for k in ('host_qemu_cpu_counter_before','host_qemu_cpu_counter_after'))
        energy_qualified='sample_first_monotonic' in row.get('energy',{})
        run['energy_qualified']=run.get('energy_qualified',True) and energy_qualified
        if not energy_qualified: row['tokens_per_board_joule']=None
        key=(row['prompt_tokens'],row['requested_output_tokens'],row.get('batch'),row.get('offered_requests_per_second'))
        groups.setdefault(key,[]).append(row)
    hostrows=[r for rows in groups.values() for r in rows if r.get('host_qemu_cpu_seconds_per_output_token') is not None]
    if hostrows:
        over=[r['host_qemu_window_excess_seconds'] for r in hostrows]
        rtt=[r[k]['guest_round_trip_seconds'] for r in hostrows for k in ('host_qemu_cpu_counter_before','host_qemu_cpu_counter_after')]
        run['host_cpu_accounting']={'intervals':len(hostrows),'window_excess_median_seconds':statistics.median(over),
            'window_excess_max_seconds':max(over),'roundtrip_median_seconds':statistics.median(rtt),'roundtrip_max_seconds':max(rtt),
            'clock_ticks_per_second':sorted({r['host_qemu_cpu_counter_before']['clock_ticks_per_second'] for r in hostrows})}
    for (prompt,output,batch,rate),rows in groups.items():
        cell={'run':run['run'],'run_pass':run['pass'],'backend':run['backend'],'prompt_tokens':prompt,
              'output_tokens':output,'batch':batch,'offered_rps':rate,'repeats':len(rows),'versions':run['versions'],
              'eligible_for_serving_comparison':run['eligible_for_serving_comparison'],
              'measurement_boundary':manifest['boundary'],'metric_contract':run['metric_contract'],
              'goodput_boundary':rows[0].get('goodput_boundary','direct-ID interval (reference only)')}
        for field in ['tokens_per_second','slo_goodput_tokens_per_second','ttft_p50_seconds','ttft_p99_seconds',
                      'ttft_seconds','itl_p50_seconds','itl_p99_seconds','tokens_per_board_joule',
                      'server_cpu_seconds_per_output_token','cpu_seconds_per_output_token',
                      'host_qemu_cpu_seconds_per_output_token','host_qemu_window_seconds',
                      'host_qemu_window_excess_seconds','host_qemu_roundtrip_max_seconds',
                      'scheduled_arrival_to_first_token_p50_seconds','scheduled_arrival_to_first_token_p99_seconds',
                      'client_dispatch_delay_p50_seconds','client_dispatch_delay_p99_seconds',
                      'goodput_window_seconds','arrival_window_seconds','response_drain_seconds',
                      'slo_goodput_requests_per_second']:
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
       'Quote 50-52 extensions: [prefill/NVFP4 matrix](../prefill-matrix.md), [Flash-Next cold/warm matrix](../flash-matrix.md), [extended validation](extended-validation.json). These use separate reporters and measurement boundaries.',
       'This is an evidence index; a passing harness process is not a correctness or 1.3x acceptance claim.','',
       '| Run (UTC) | Engine | Process completed | Qualification | GPU stop |','| --- | --- | --- | --- | --- |']
for r in runs:
    lines.append(f"| [{r['run']}]({r['run']}/manifest.json) | {r['backend']} | {r['pass']} | {r['qualification']} | {r['gpu_stop']} |")
lines+=['','Small result JSON/console files are retained here. Large traces, request-level output and caches remain outside Git at each manifest\'s `raw` path.',
        'Failed bootstrap trials are superseded by successful runs, when available; they are not zero-throughput measurements.','']
(root/'README.md').write_text('\n'.join(lines))
matrix=['# Full measured matrix','',
        'Every table: g485 RTX 5090 VFIO, UTC date/versions in its run heading. Fixed-batch cells summarize three repeats; open-loop cells have one finite arrival train. Quantiles are medians of per-repeat quantiles, except direct TTFT P99 is the maximum of three observations. Unknown means unobservable, not zero. NVML utilization is coarse activity, not SM occupancy or exact GPU busy fraction.',
        'TTFT uses actual submission; scheduled-arrival latency and dispatch delay remain separate in summary.json. Open-loop goodput uses the half-open N/rate arrival window, with responses drained afterwards; synchronized closed-loop rows use complete batch-cycle time. Drain-inclusive output throughput remains a separate metric. Goodput bounds reflect unobservable bundled-token intervals, not statistical confidence intervals. See [metric corrections](../metric-corrections.md) for the historical definitions and corrections. A completed process does not qualify custom-kernel numerics.','']
matrix+=['Physical-host QEMU CPU brackets each traffic cell and includes guest client/kernel/monitor/KVM plus the boundary rendezvous. It excludes boot/warmup and unrelated host/controller processes. Counter endpoints, resolution, round trips and the slightly wider CPU window are retained in metrics; old boot-to-exit totals are never substituted for missing per-cell CPU.','']
def fmt(v,scale=1):return 'unknown' if v is None else f'{v*scale:.3f}'
for run in runs:
    selected=[c for c in cells if c['run']==run['run']]
    if not selected:continue
    versions=run['versions'] or {}
    version=versions.get({'vllm':'vllm','sglang':'sglang','trtllm':'tensorrt_llm'}.get(run['backend'],'torch'))
    command='server-command.json' if run['command'] else 'manifest.json'
    matrix += [f"## {run['run']} / {run['backend']} {version}", '',
               f"g485 RTX 5090, {run['date_utc']}; Torch {versions.get('torch')}, Transformers {versions.get('transformers')}. {run['qualification']}. Contract: {run['metric_contract']}. Energy qualified: {run.get('energy_qualified')}. [Command]({run['run']}/{command}), [environment]({run['run']}/environment.json).",'',
               '| Input/output | Batch or offered rps | Drain-inclusive output t/s | TTFT P50/P99 ms | ITL P50/P99 ms | SLO goodput t/s (row window) | NVML activity % | Guest server/direct CPU ms/token | Physical host QEMU CPU ms/token | Output tokens/board J |',
               '| --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: |']
    for c in selected:
        slo=fmt(c['slo_goodput_tokens_per_second'])
        if c['slo_goodput_tokens_per_second'] is None and c['goodput_lower_bound_tokens_per_second'] is not None:
            slo=f"unknown [{fmt(c['goodput_lower_bound_tokens_per_second'])}, {fmt(c['goodput_upper_bound_tokens_per_second'])}]"
        cpu=c['server_cpu_seconds_per_output_token'] if c['server_cpu_seconds_per_output_token'] is not None else c['cpu_seconds_per_output_token']
        load=f"B{c['batch']}" if c['batch'] is not None else f"{c['offered_rps']} rps"
        matrix.append(f"| {c['prompt_tokens']}/{c['output_tokens']} | {load} | {fmt(c['tokens_per_second'])} | {fmt(c['ttft_p50_seconds'],1000)} / {fmt(c['ttft_p99_seconds'],1000)} | {fmt(c['itl_p50_seconds'],1000)} / {fmt(c['itl_p99_seconds'],1000)} | {slo} | {fmt(c['nvml_gpu_util_mean_percent'])} | {fmt(cpu,1000)} | {fmt(c['host_qemu_cpu_seconds_per_output_token'],1000)} | {fmt(c['tokens_per_board_joule'])} |")
    matrix.append('')
(root/'matrix.md').write_text('\n'.join(matrix))
host=['# Physical host CPU follow-up','',
      'Machine: g485 / Intel Core Ultra 9 285K / RTX 5090 VFIO; four-vCPU 24-GiB Debian guests, NVIDIA 615.78.08, Qwen3-0.6B BF16. UTC date and complete engine/Torch/Transformers versions accompany each table. Counts use medians of three repeats at 128 input / 128 output; all other shapes and open-loop loads are in [matrix.md](matrix.md).','',
      'Physical QEMU CPU is host user+system CPU across all QEMU threads, including guest server/client/kernel/monitor and KVM. It brackets the traffic interval, includes the boundary rendezvous, and excludes boot/warmup, the outer controller and unrelated host processes. Guest server/direct CPU is a separate counter with a narrower work boundary. Their difference is not isolated OS overhead.','',
      'Counter tick rates are recorded per run (100 Hz gives 10-ms tick resolution). Unique serial requests and shared-file replies avoid guest/host clock synchronization. Endpoints, actual CPU windows and round trips are retained in metrics. Response delay after the final host sample lies outside the CPU bracket; a maximum round trip is not the same as maximum bracket excess. No unmeasured CPU correction is applied.','']
for r in runs:
    if not r['pass'] or 'host_cpu_accounting' not in r:continue
    v=r['versions'] or {};account=r['host_cpu_accounting'];version=v.get({'vllm':'vllm','sglang':'sglang','trtllm':'tensorrt_llm'}.get(r['backend'],'torch'))
    command='server-command.json' if r['command'] else 'manifest.json'
    host += [f"## {r['run']} / {r['backend']} {version}",'',
        f"g485 RTX 5090, {r['date_utc']}; Torch {v.get('torch')}, Transformers {v.get('transformers')}. [Command]({r['run']}/{command}), [environment]({r['run']}/environment.json), [measured cells and counter endpoints]({r['run']}/metrics.json).",'',
        '| Batch | Output t/s | Guest server/direct CPU ms/token | Physical host QEMU CPU ms/token |',
        '| ---: | ---: | ---: | ---: |']
    for c in cells:
        if c['run']!=r['run'] or c['prompt_tokens']!=128 or c['output_tokens']!=128 or c['batch'] is None:continue
        cpu=c['server_cpu_seconds_per_output_token'] if c['server_cpu_seconds_per_output_token'] is not None else c['cpu_seconds_per_output_token']
        host.append(f"| {c['batch']} | {fmt(c['tokens_per_second'])} | {fmt(cpu,1000)} | {fmt(c['host_qemu_cpu_seconds_per_output_token'],1000)} |")
    host += ['',f"{account['intervals']} measured CPU brackets, counter tick rates {account['clock_ticks_per_second']} Hz. CPU-window excess over the traffic interval: median {fmt(account['window_excess_median_seconds'],1000)} ms, maximum {fmt(account['window_excess_max_seconds'],1000)} ms. Rendezvous round trip: median {fmt(account['roundtrip_median_seconds'],1000)} ms, maximum {fmt(account['roundtrip_max_seconds'],1000)} ms.",'']
(root/'host-cpu.md').write_text('\n'.join(host))
print(json.dumps({'runs':len(runs),'completed':sum(r['pass'] for r in runs),'measured_cells':len(cells)}))
