#!/usr/bin/env python3
"""Render only real whole-path/offload observations; preserve unknown fields."""
import json
import math
from pathlib import Path
import statistics
import time

root=Path(__file__).resolve().parents[2]/'docs/perf/results'
def load(p):return json.loads(p.read_text())

def config(p):
    command=load(p/'server-command.json') if (p/'server-command.json').exists() else []
    parts=[]
    for flag in ('--cpu-offload-gb','--offload-group-size','--offload-num-in-group','--offload-prefetch-step','--n-gpu-layers'):
        if flag in command:parts.append(flag+'='+str(command[command.index(flag)+1]))
    return ', '.join(parts) or 'resident weights'
def fmt(x,n=3):return 'unknown' if x is None else f'{x:.{n}f}'

def percentile(values,q):
    return sorted(values)[max(0,math.ceil(q*len(values))-1)] if values else None
def median(rows,key,scale=1):
    values=[r[key]*scale for r in rows if r.get(key) is not None]
    return statistics.median(values) if values else None
def union(intervals):
    end=float('-inf');value=0
    for a,b in sorted(intervals):value+=max(0,b-max(a,end));end=max(end,b)
    return value

lines=['# Whole-path measurements',
    '',f'Generated {time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())}. Every row is **g485 / modelos-vfio / RTX 5090 VFIO**, four vCPUs.',
    'The run ID supplies the UTC measurement date/time; links bind commands, versions, image/source hashes and measurement boundary.',
    'Server latency cells are medians of repeat statistics (P99 is the median repeat P99, not a pooled tail or confidence interval).',
    'GPU profiles are separate instrumented cohorts. Their layer intervals overlap and must not be added to partition request latency.',
    'Short-output throughput is output tokens/s; compare request rates/TTFT as well. One output token makes output tokens/s equal requests/s.',
    '', '## Ordinary Linux service and offload matrices','',
    '| Run / engine version / tool | Input/output | Batch | Repeats / requests | Output token/s | TTFT P50/P99 ms | ITL P50/P99 ms | SLO goodput lower/upper token/s | QEMU CPU ms/output token |',
    '| --- | --- | ---: | --- | ---: | --- | --- | --- | ---: |']
runs=[]
for p in sorted(root.glob('20*')):
    if not (p/'manifest.json').exists():continue
    m=load(p/'manifest.json')
    if m.get('suite') not in ('path','offload'):continue
    if m.get('precision','bf16')!='bf16':continue  # NVFP4 is in extended-report.py.
    rows=load(p/'metrics.json') if (p/'metrics.json').exists() else []
    env=load(p/'environment.json') if (p/'environment.json').exists() else {}
    backend=m['backend'];version=env.get('versions',{}).get(backend,'b12032' if backend=='llama' else 'unknown')
    runs.append((p,m,env,rows))
    for shape in sorted({(r['prompt_tokens'],r['requested_output_tokens'],r['batch']) for r in rows}):
        cells=[r for r in rows if (r['prompt_tokens'],r['requested_output_tokens'],r['batch'])==shape]
        n=sum(r['requests'] for r in cells)
        lines.append(f'| [{p.name}]({p.name}/manifest.json) / {backend} {version} / {config(p)} / {m.get("profile_tool","kineto")} | {shape[0]}/{shape[1]} | {shape[2]} | {len(cells)} / {n} | {fmt(median(cells,"tokens_per_second"),2)} | {fmt(median(cells,"ttft_p50_seconds",1000))}/{fmt(median(cells,"ttft_p99_seconds",1000))} | {("n/a" if shape[1]==1 else fmt(median(cells,"itl_p50_seconds",1000))+"/"+fmt(median(cells,"itl_p99_seconds",1000)))} | {fmt(median(cells,"goodput_lower_bound_tokens_per_second"),2)}/{fmt(median(cells,"goodput_upper_bound_tokens_per_second"),2)} | {fmt(median(cells,"host_qemu_cpu_seconds_per_output_token",1000))} |')
lines += ['', '## Separate Kineto cohorts: measured intervals along layers 1–6','',
    'All rows: g485 RTX 5090, versions/date/command from the named run, exact shape and batch below. Units are **milliseconds per complete client cohort**, not per output token.',
    'L1 kernel union; L2 memcpy/memset union; L3 CUDA launch API union; L4 scheduling-name CPU annotation union; L5 request/protocol-name CPU annotation union; L6 allocation-name CPU/API annotation union.',
    'L4/L5 include enclosing scopes and waiting; these are trace coverage, not exclusive CPU execution or causal time. Fault counts do not measure fault service duration.',
    '', '| Run | Input/output | Batch | Profiled client wall | L1 | L2 | L3 | L4 coverage | L5 coverage | L6 coverage | Minor/major faults |',
    '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |']
for p,m,env,rows in runs:
    if not (p/'path-decomposition.json').exists():continue
    for r in load(p/'path-decomposition.json')['profiles']:
        g=r.get('layer_observed_union_us')
        if not g:continue
        values=[fmt(r['client_window_us']/1000)]+[fmt(g[k]/1000) for k in ('kernel','copy','launch','scheduling','request_path','allocation')]
        lines.append(f'| [{p.name}]({p.name}/path-decomposition.json) | {r["shape"][0]}/{r["shape"][1]} | {r["batch"]} | '+ ' | '.join(values)+f' | {r["minor_faults_delta"]}/{r["major_faults_delta"]} |')
lines += ['', '## Copy volumes and fusion ceilings in those same cohorts','',
    'Machine, versions, date, shape and batch match the linked Kineto cohorts above. HtoD/DtoH/DtoD are **observed memcpy payload bytes**; memset is excluded from byte totals.',
    'UVA loads from host memory occur inside GPU kernels and are not memcpy events. They must not be reported as zero PCIe traffic.',
    'The kernel-reduction requirement is `(1-1/1.3)*client_wall/kernel_union`; >100% means kernel deletion alone cannot reach 1.3x at that boundary.',
    'Named elementwise deletion is an optimistic upper bound from norm/activation/RoPE/KV-store symbols, not a prediction that fusion removes all their math.',
    '', '| Run | Input/output | Batch | HtoD / DtoH / DtoD bytes per output token | Kernel share of profiled client wall | Kernel reduction required for 1.3x | Delete all named elementwise ceiling | Delete all GPU copies ceiling |',
    '| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |']
for p,m,env,rows in runs:
    if not (p/'path-decomposition.json').exists():continue
    for r in load(p/'path-decomposition.json')['profiles']:
        if 'copies' not in r:continue
        denom=r['batch']*r['shape'][1];copies=r['copies']
        sizes=[sum(v['bytes'] for k,v in copies.items() if direction in k)/denom for direction in ('HtoD','DtoH','DtoD')]
        lines.append(f'| [{p.name}]({p.name}/path-decomposition.json) | {r["shape"][0]}/{r["shape"][1]} | {r["batch"]} | '+ ' / '.join(fmt(x,1) for x in sizes)+f' | {fmt(r["kernel_fraction_of_client_window"]*100,2)}% | {fmt(r["fusion_required_kernel_time_reduction_for_1_3x"]*100,2)}% | {fmt(r["elementwise_complete_deletion_ceiling"],5)}x | {fmt(r["all_copy_deletion_ceiling"],5)}x |')
lines += ['', '## Sampled PCIe traffic controls','',
    'All rows: g485 RTX 5090 VFIO, the linked run identifies versions/date. NVML RX/TX rates cover 20-ms hardware windows and are sampled at 50 ms.',
    'Integrals are approximate **reported KB/output token**, not cumulative hardware bytes or memcpy-only traffic. Raw samples are retained outside Git with each run.',
    '', '| Run | Input/output | Batch | PCIe RX KB/output token | PCIe TX KB/output token | Output token/s |',
    '| --- | --- | ---: | ---: | ---: | ---: |']
for p,m,env,rows in runs:
    for shape in sorted({(r['prompt_tokens'],r['requested_output_tokens'],r['batch']) for r in rows}):
        cells=[r for r in rows if (r['prompt_tokens'],r['requested_output_tokens'],r['batch'])==shape]
        rates={}
        for direction in ('rx','tx'):
            v=[r['energy'].get('pcie_'+direction+'_integrated_kb')/r['output_tokens'] for r in cells if r.get('output_tokens') and r['energy'].get('pcie_'+direction+'_integrated_kb') is not None]
            rates[direction]=statistics.median(v) if v else None
        if not any(v is not None for v in rates.values()):continue
        lines.append(f'| [{p.name}]({p.name}/metrics.json) | {shape[0]}/{shape[1]} | {shape[2]} | {fmt(rates["rx"],1)} | {fmt(rates["tx"],1)} | {fmt(median(cells,"tokens_per_second"),2)} |')
lines += ['', '## Nsight Systems cross-checks','',
    'All rows: g485 RTX 5090 VFIO, Nsight Systems 2026.3.2.476. Engine/version/date are in the linked run. Each row is one instrumented cohort; API/OSRT unions overlap GPU work and each other.',
    'Wall/kernel/copy/launch/allocator/OSRT units are ms. OSRT includes blocked waits, not just active CPU or networking work. Explicit UTC export aligns same-guest client and trace clocks.',
    '', '| Run | Input/output | Batch | Client wall | GPU kernel | GPU copies | Launch API | Allocator API | OSRT coverage | Kernel share | Kernel reduction for 1.3x |',
    '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
for p,m,env,rows in runs:
    if not (p/'nsys-decomposition.json').exists():continue
    trace=load(p/'nsys-decomposition.json')
    unverified=trace.get('cuda_event_completeness','').startswith('unverified')
    quality=' **CUDA completeness unverified**' if unverified else ''
    for r in trace['cohorts']:
        g=r['layer_observed_union_ns']
        values=[fmt(r['client_window_ns']/1e6)]+[fmt(g[k]/1e6) for k in ('kernel','copy','launch','allocation','osrt')]
        ratio='unqualified | unqualified' if unverified else fmt(r['kernel_fraction']*100,2)+'% | '+fmt(r['fusion_required_kernel_reduction_for_1_3x']*100,2)+'%'
        lines.append(f'| [{p.name}]({p.name}/nsys-decomposition.json){quality} | {r["shape"][0]}/{r["shape"][1]} | {r["batch"]} | '+' | '.join(values)+' | '+ratio+' |')
lines += ['', '## Exclusive observed wall intervals and engine scheduling counters','',
    'These five intervals partition the same profiled client cohort exactly. Before/after GPU and internal gaps remain unattributed across CPU, submission, scheduling and protocol unless a native counter identifies them. Incomplete CUDA captures cannot establish idle time.',
    '', '| Run | Input/output | Batch | Before GPU ms | Kernel ms | Copy without kernel ms | Internal GPU gaps ms | After GPU ms |',
    '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
for p,m,env,rows in runs:
    if not (p/'nsys-decomposition.json').exists():continue
    trace=load(p/'nsys-decomposition.json')
    if trace.get('cuda_event_completeness','').startswith('unverified'):continue
    for r in trace['cohorts']:
        part=r['exclusive_wall_partition_ns'];assert sum(part.values())==r['client_window_ns']
        lines.append(f'| [{p.name}]({p.name}/nsys-decomposition.json) | {r["shape"][0]}/{r["shape"][1]} | {r["batch"]} | '+' | '.join(fmt(v/1e6) for v in part.values())+' |')
lines += ['', '| Run | Input/output | Batch | Engine histogram | Count-matched mean ms | Client mean ms |',
    '| --- | --- | ---: | --- | ---: | ---: |']
for p,m,env,rows in runs:
    if not (p/'nsys-decomposition.json').exists():continue
    for r in load(p/'nsys-decomposition.json')['cohorts']:
        for name,value in r.get('engine_mean_seconds_with_exact_cohort_count',{}).items():
            lines.append(f'| [{p.name}]({p.name}/nsys-decomposition.json) | {r["shape"][0]}/{r["shape"][1]} | {r["batch"]} | {name} | {fmt(value*1000)} | {fmt(r["client_request_mean_seconds"]*1000)} |')
lines += ['', '## Linux fault and client-protocol observations','',
    'All rows: g485 RTX 5090 VFIO; engine/version/date are linked. Faults come from the sampled server process tree, not from subtracting guest-wide totals. Minor-fault counts do not establish service duration.',
    'Client encoding/parse numbers are medians of per-request thread CPU measurements where recorded. Connection duration is aiohttp callback wall time for newly created connections, not an exclusive server TCP cost.',
    '', '| Run | Input/output | Batch | Minor faults/request | Total major faults | Client JSON encode P50 us | Client SSE JSON parse P50 us | New-connection P50 ms |',
    '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
for p,m,env,rows in runs:
    path=Path(m['raw'])/'requests.jsonl';raw={}
    if path.exists():
        for line in path.read_text().splitlines():
            d=json.loads(line);raw[d['row']]=d['requests']
    for shape in sorted({(r['prompt_tokens'],r['requested_output_tokens'],r['batch']) for r in rows}):
        cells=[(i,r) for i,r in enumerate(rows) if (r['prompt_tokens'],r['requested_output_tokens'],r['batch'])==shape]
        count=sum(r['requests'] for i,r in cells)
        minor=sum(r['process_counters_after']['minor_faults']-r['process_counters_before']['minor_faults'] for i,r in cells)/count
        major=sum(r['process_counters_after']['major_faults']-r['process_counters_before']['major_faults'] for i,r in cells)
        records=[record for i,r in cells for record in raw.get(i,[])]
        values={}
        for key in ('client_json_encode_cpu_ns','client_sse_json_parse_cpu_ns'):
            v=[r[key]/1000 for r in records if key in r];values[key]=statistics.median(v) if v else None
        connections=[]
        for r in records:
            trace=r.get('client_trace',{});aa=trace.get('on_connection_create_start',[]);bb=trace.get('on_connection_create_end',[])
            connections += [(y['monotonic']-x['monotonic'])*1000 for x,y in zip(aa,bb)]
        connect=statistics.median(connections) if connections else None
        lines.append(f'| [{p.name}]({p.name}/metrics.json) | {shape[0]}/{shape[1]} | {shape[2]} | {fmt(minor)} | {major} | {fmt(values["client_json_encode_cpu_ns"])} | {fmt(values["client_sse_json_parse_cpu_ns"])} | {fmt(connect)} |')
lines += ['', '## Host and guest CPU/storage boundaries','',
    'All rows: g485 RTX 5090 VFIO, linked versions/date and exact shape/batch. Guest process-tree user/system CPU is execution time, not exclusive critical-path time. Physical QEMU storage read_bytes includes all guest file reads, not pure model/expert reads. Unrecorded counters stay unknown.',
    '', '| Run | Input/output | Batch | Guest server user ms/output | Guest server system ms/output | Physical QEMU storage read bytes/output |',
    '| --- | --- | ---: | ---: | ---: | ---: |']
for p,m,env,rows in runs:
    for shape in sorted({(r['prompt_tokens'],r['requested_output_tokens'],r['batch']) for r in rows}):
        cells=[r for r in rows if (r['prompt_tokens'],r['requested_output_tokens'],r['batch'])==shape]
        values=[]
        for field in ('user_cpu_seconds','system_cpu_seconds'):
            v=[(r['process_counters_after'][field]-r['process_counters_before'][field])*1000/r['output_tokens'] for r in cells if field in r['process_counters_before'] and r['output_tokens']]
            values.append(statistics.median(v) if v else None)
        reads=[]
        for r in cells:
            before=r.get('host_qemu_cpu_counter_before',{}).get('host_qemu_storage_io',{});after=r.get('host_qemu_cpu_counter_after',{}).get('host_qemu_storage_io',{})
            if 'read_bytes' in before and 'read_bytes' in after and r['output_tokens']:reads.append((after['read_bytes']-before['read_bytes'])/r['output_tokens'])
        values.append(statistics.median(reads) if reads else None)
        if all(v is None for v in values):continue
        lines.append(f'| [{p.name}]({p.name}/metrics.json) | {shape[0]}/{shape[1]} | {shape[2]} | '+' | '.join(fmt(v) for v in values)+' |')
lines += ['', '## Current ModelOS TCP service','',
    'All rows: g485 RTX 5090, four-vCPU/eight-GiB kernel-only service, BF16 weights/FP32 arithmetic, source/image/date in each manifest. One cohort per cell; no reliable P99 is implied.',
    'The earlier persistent core accepts prompts up to 128; the frozen current graph TCP image accepts up to 1024. Both admit at most eight domains. Rejections remain part of the result.',
    'GPU globaltimer intervals measure productive body work; a polling resident kernel being NVML-busy does not mean productive work or occupancy.',
    'CPU submission, ready-queue waiting and socket-send totals overlap GPU work and other requests. Different host/guest/GPU clocks prohibit subtracting absolute epochs.',
    '', '| Run | Input/output | Offered batch | Completed / errors | Cohort wall ms | Output token/s | TTFT P50/P99 ms | ITL P50/P99 ms | SLO goodput lower/upper token/s | Productive GPU union ms | CPU submission union ms | Ready wait sum ms | Token send sum ms | Domain allocation sum us |',
    '| --- | --- | ---: | --- | ---: | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |']
for p in sorted(root.glob('20*-native-*')):
    if not (p/'native-metrics.json').exists() or not (p/'manifest.json').exists():continue
    data=load(p/'native-counters.json') if (p/'native-counters.json').exists() else {'steps':[],'domains':[]}
    for r in load(p/'native-metrics.json'):
        ids={x['id'] for x in r['requests']};steps=[x for x in data['steps'] if x['id'] in ids];domains=[x for x in data['domains'] if x['id'] in ids]
        gpu=union([(x['gpu_begin'],x['gpu_end']) for x in steps])/1e6 if steps else None
        submit=union([(x['cpu_begin'],x['cpu_submit']) for x in steps])/1e6 if steps else None
        wait=sum(x['ready_wait_ns'] for x in domains)/1e6 if domains else None
        send=sum(x['token_send_ns'] for x in domains)/1e6 if domains else None
        alloc=sum(x['alloc_ns'] for x in domains)/1e3 if domains else None
        if data.get('accounts'):
            accounts=[x for x in data['accounts'] if x['id'] in ids]
            if accounts:
                gpu=sum(x['gpu_ns'] for x in accounts)/1e6;submit=sum(x['submit_ns'] for x in accounts)/1e6
                wait=sum(x['scheduler_wait_ns'] for x in accounts)/1e6;send=sum(x['send_ns'] for x in accounts)/1e6;alloc=sum(x['alloc_ns'] for x in accounts)/1e3
        itls=[v*1000 for x in r['requests'] for v in x['itl_seconds']]
        itl='n/a' if r['requested_output_tokens']==1 else fmt(percentile(itls,.5))+'/'+fmt(percentile(itls,.99))
        latency=fmt(r['ttft_p50_seconds']*1000 if r['ttft_p50_seconds'] is not None else None)+'/'+fmt(r['ttft_p99_seconds']*1000 if r['ttft_p99_seconds'] is not None else None)
        goodput=fmt(r['goodput_lower_bound_tokens_per_second'])+'/'+fmt(r['goodput_upper_bound_tokens_per_second'])
        rate=fmt(r['tokens_per_second'],4) if r['output_tokens'] else 'rejected; n/a'
        manifest=load(p/'manifest.json');status='pass' if manifest.get('pass') else 'partial, QEMU '+str(manifest.get('qemu_exit','pending'))
        lines.append(f'| [{p.name}]({p.name}/manifest.json) / {status} | {r["prompt_tokens"]}/{r["requested_output_tokens"]} | {r["batch"]} | {len(r["requests"])-r["errors"]} / {r["errors"]} | {fmt(r["elapsed_seconds"]*1000)} | {rate} | {latency} | {itl} | {goodput} | {fmt(gpu)} | {fmt(submit)} | {fmt(wait)} | {fmt(send)} | {fmt(alloc)} |')
lines += ['', '## Frozen current native graph image: per-completed-request accounting','',
    'Image e8b440575e2e, Linux f152463669f2 plus retained c11a8ad9 patch. Columns are means over completed requests, in ms. Allocation is in us. These per-request queue waits overlap other requests and must not be added across the batch. Completion/loop and boundary residuals retain unknown causes; the boundary includes any account-lock wait before OUT_DONE. GPU body sums are serialized by the executor lock.',
    '', '| Run | Input/output | Offered batch | Completed | Request wall mean ms | GPU ms | Submission ms | Executor mutex wait ms | Completion/loop residual ms | Ready wait ms | Token send ms | Allocation us | Boundary residual ms |',
    '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
for p in sorted(root.glob('*-native-current-*')):
    if not (p/'native-decomposition.json').exists():continue
    for r in load(p/'native-decomposition.json')['cohorts']:
        g=r['request_mean_phase_ns']
        if not g:continue
        values=[fmt(r['request_mean_wall_ns']/1e6)]+[fmt(v/(1000 if k=='descriptor_allocation' else 1e6)) for k,v in g.items()]
        lines.append(f'| [{p.name}]({p.name}/native-decomposition.json) | {r["shape"][0]}/{r["shape"][1]} | {r["batch"]} | {r["completed"]} | '+' | '.join(values)+' |')
context='Table labels: g485 / modelos-vfio / RTX 5090 / driver 615.78.08; vLLM 0.32.0 (Torch 2.13.0), SGLang 0.5.23 (Torch 2.14.1), llama.cpp b12032/CUDA 12.8; earlier native c165dd7b0+timing patch, current native graph image e8b440575e2e / Linux f152463669f2+c11a8ad9 patch. Qwen3-0.6B for path/native, Qwen3-8B for offload; shape/batch in each row, UTC date/time in its run ID. All commands/configuration are linked.'
lines += ['', '## Current native TCP connection cross-check','',
    'All requests with recorded connection milestones, including rejected requests. socket.create_connection wall ends before the payload is submitted; it is not GPU execution or an exclusive server TCP-kernel counter. One offered B16 cohort per run.',
    '', '| Run | Input/output | Batch | Connection observations | Connection P50/P99 ms | Completed / errors | GPU body / cohort wall |',
    '| --- | --- | ---: | ---: | --- | --- | --- |']
for p in sorted(root.glob('*-native-current-*')):
    if not (p/'native-decomposition.json').exists():continue
    for r in load(p/'native-decomposition.json')['cohorts']:
        if not r.get('client_connection_observations'):continue
        lines.append(f'| [{p.name}]({p.name}/native-decomposition.json) | {r["shape"][0]}/{r["shape"][1]} | {r["batch"]} | {r["client_connection_observations"]} | {fmt(r["client_connection_p50_seconds"]*1000)}/{fmt(r["client_connection_p99_seconds"]*1000)} | {r["completed"]}/{r["errors"]} | {fmt(r["gpu_fraction_of_cohort"]*100,2)}% |')
rendered=[]
for line in lines:
    rendered.append(line)
    if line.startswith('## '):rendered+=['',context]
(root/'path-matrix.md').write_text('\n'.join(rendered)+'\n')
print(root/'path-matrix.md')
