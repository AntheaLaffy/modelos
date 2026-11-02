#!/usr/bin/env python3
"""Render quote 50-52 evidence from completed runs; no synthetic result rows."""
import json
from pathlib import Path
import statistics
from metrics import percentile

ROOT=Path(__file__).resolve().parents[2]/'docs/perf'
RESULTS=ROOT/'results'
def load(p):return json.loads(p.read_text())
def fmt(v,scale=1):return 'unknown' if v is None else f'{v*scale:.3f}'
def table(lines,head,rows):
    lines.extend(['','| '+' | '.join(head)+' |','|'+'|'.join(['---']*len(head))+'|'])
    lines.extend('| '+' | '.join(map(str,r))+' |' for r in rows);lines.append('')

runs=[]
for p in sorted(RESULTS.glob('20261102T*/manifest.json')):
    if p.parent.name<'20261102T030000Z':continue
    m=load(p)
    if m.get('pass'):runs.append((p.parent,m))
lines=['# Prefill-only matrix: quote 50',
    '', 'Machine: g485 / modelos-vfio / RTX 5090 VFIO; 2026-11-02 UTC. Linux 6.12.113+deb13-amd64, driver 615.78.08, 4 vCPU / 24 GiB guest. Qwen3-0.6B. Exact package versions and commands are linked per run.',
    '', 'Warm engine after two 128/8 requests, fresh independently sampled input IDs, loopback HTTP/SSE, tokenizer excluded. Per-shape first-use work can remain in this uninstrumented sweep and its outliers are retained. Each cell has three repeats of 16 requests; closed-loop batches include final response drain. Prompt-token/s is input tokens divided by complete cell wall time. 2048/4 includes three decode steps; output=1 performs prefill plus first-token sampling. TTFT P50/P99 are pooled across the 48 individual requests, not percentiles of per-repeat percentiles. B4 is offered concurrency, not a promise that every engine step packs all four requests. This is not a cold model-load measurement.']
selected={};summary=[]
for p,m in runs:
    if m.get('suite')!='prefill' or m.get('profile_tool')=='nsys' or not (p/'metrics.json').exists():continue
    key=(m['backend'],m.get('precision','bf16'))
    if key in selected:continue
    selected[key]=p
    environment=load(p/'environment.json');versions=environment['versions'];version=versions.get({'trtllm':'tensorrt_llm'}.get(m['backend'],m['backend']))
    lines.extend(['',f"## {m['backend']} {version}, {key[1]}; {m['date_utc']}",f"[Manifest/config]({p.relative_to(ROOT)}/manifest.json), [environment]({p.relative_to(ROOT)}/environment.json), [server command]({p.relative_to(ROOT)}/server-command.json). GPU/host shape and date as above; precision {key[1]}."])
    if key[1]=='nvfp4':lines+=['All measured NVFP4 prefill configurations select FP8 KV from the checkpoint, as recorded in their server logs. BF16-KV controls are separate. Model weights and whole-service KV allocation are different footprint boundaries.']
    if m['backend']=='trtllm':lines+=['TRT-LLM uses its PyTorch backend, chunked prefill, max_num_tokens=8192, max_batch_size=128. The request explicitly uses detokenize=false and token-ID output. The vLLM/SGLang rows retain server detokenization; these output paths are not identical.']
    rows=load(p/'metrics.json');raw=Path(m['raw'])/'requests.jsonl'
    requests={r['row']:r['requests'] for r in map(json.loads,raw.read_text().splitlines())} if raw.exists() else {}
    rendered=[]
    for shape in sorted({(r['prompt_tokens'],r['requested_output_tokens'],r['batch']) for r in rows}):
        indices=[i for i,r in enumerate(rows) if (r['prompt_tokens'],r['requested_output_tokens'],r['batch'])==shape]
        rs=[rows[i] for i in indices];ts=[r['ttft_seconds'] for i in indices for r in requests.get(i,[]) if r.get('ttft_seconds') is not None]
        assert all(r['errors']==0 for r in rs)
        item={'run':p.name,'backend':m['backend'],'precision':key[1],'shape':shape[:2],'batch':shape[2],
            'machine':m['machine'],'date_utc':m['date_utc'],'engine_version':version,'versions':versions,
            'command_file':str(p.relative_to(ROOT)/'server-command.json'),'manifest_file':str(p.relative_to(ROOT)/'manifest.json'),
            'measurement_boundary':'Warm engine after 128/8 startup warmup, shape-first-use work retained, pretokenized loopback HTTP through response drain; TRT output detokenize=false, other engines retain server detokenization',
            'prompt_tokens_per_second_median':statistics.median(r['prefill_prompt_tokens_per_second'] for r in rs),
            'output_tokens_per_second_median':statistics.median(r['tokens_per_second'] for r in rs),
            'ttft_p50_seconds':percentile(ts,.5),'ttft_p99_seconds':percentile(ts,.99),
            'vram_used_peak_bytes':max((r['energy'].get('vram_used_peak_bytes') or 0 for r in rs),default=0) or None}
        measured=[x for i in indices for x in requests.get(i,[])]
        item['client_json_encode_mean_cpu_ns']=statistics.mean(x['client_json_encode_cpu_ns'] for x in measured) if measured and all('client_json_encode_cpu_ns' in x for x in measured) else None
        item['client_sse_parse_mean_cpu_ns']=statistics.mean(x['client_sse_json_parse_cpu_ns'] for x in measured) if measured and all('client_sse_json_parse_cpu_ns' in x for x in measured) else None
        summary.append(item)
        rendered.append([f'{shape[0]}/{shape[1]}',shape[2],fmt(item['prompt_tokens_per_second_median']),fmt(item['output_tokens_per_second_median']),fmt(item['ttft_p50_seconds'],1000),fmt(item['ttft_p99_seconds'],1000),fmt(item['vram_used_peak_bytes'],1e-9),fmt(item['client_json_encode_mean_cpu_ns'],.001),fmt(item['client_sse_parse_mean_cpu_ns'],.001)])
    table(lines,['Input/output','B','prompt token/s','output token/s','TTFT P50 ms','TTFT P99 ms','sampled device peak GB incl. KV','L5 client encode CPU us/req','L5 SSE JSON CPU us/req'],rendered)
    lines+=['Device-memory peak is the maximum of 50-ms NVML samples during traffic; short transients can be missed. It is not just model weights. Unknown means this field was absent from the frozen meter, not zero allocation.']
lines+=['## Current ModelOS graph TCP service, BF16; 2026-11-02 UTC',
    '', 'Same g485/RTX 5090; four-vCPU, 8-GiB ModelOS guest; graph image SHA e8b440575e2e5a64568f5fc19493a7b940df19e365a64fc4fc3079876e411113. Raw TCP/token-ID boundary differs from Linux HTTP; one cohort per cell gives no stable tail distribution. Unsupported lengths are explicit rejections, not throughput results.']
rendered=[]
for p,m in runs:
    if 'native-current-' not in p.name or not (p/'native-metrics.json').exists():continue
    for r in load(p/'native-metrics.json'):
        if r['prompt_tokens'] not in (512,1024,2048,4096) or r['requested_output_tokens'] not in (1,4):continue
        ok=sum(not x['error'] for x in r['requests']);rate=r['prompt_tokens']*ok/r['elapsed_seconds'] if ok else None
        rendered.append([f"[{r['prompt_tokens']}/{r['requested_output_tokens']}]({p.relative_to(ROOT)}/manifest.json)",r['batch'],ok,r['errors'],fmt(rate),fmt(r.get('ttft_p50_seconds'),1000)])
table(lines,['Input/output, config','B','completed','rejected','prompt token/s','TTFT P50 ms'],rendered)
rendered=[]
for p,m in runs:
    if 'native-current-' not in p.name or not (p/'native-decomposition.json').exists():continue
    for r in load(p/'native-decomposition.json')['cohorts']:
        if r['shape'][0] not in (512,1024,2048,4096) or r['shape'][1] not in (1,4) or not r['completed']:continue
        d=r['request_mean_phase_ns']
        rendered.append([f"{r['shape'][0]}/{r['shape'][1]}",r['batch'],fmt(r['request_mean_wall_ns'],1e-6),fmt(d['gpu_body'],1e-6),fmt(d['cpu_submission'],1e-6),fmt(d['submission_mutex_wait']+d['scheduler_ready_wait'],1e-6),fmt(d['token_send_calls'],1e-6),fmt(d['descriptor_allocation'],1e-6),fmt(d['completion_and_loop_remainder']+d['unattributed_boundary'],1e-6)])
lines+=['', 'ModelOS native account, same image/date/precision as above: per-request mean milliseconds. GPU globaltimer measures the graph body, including in-kernel memory traffic; ktime measures submission, scheduler waiting, send calls and descriptor allocation. Residual retains completion/loop plus uncovered boundary; it is not assigned to TCP or the OS. The request phase partition and counters are in each native-decomposition.json. Boot weight copy remains outside warm requests; in-request KV/control byte volume is unknown.']
table(lines,['I/O','B','wall ms','L1 GPU body ms','L3 submit ms','L4 waits ms','L5 send calls ms','L6 descriptor alloc ms','explicit residual ms'],rendered)
lines+=['## Layers 1-6: instrumented observations',
    '', 'Machine/date/precision/engine as the linked run. These durations overlap: name-selected scheduler/HTTP annotations can span an entire request while waiting for GPU work. They are coverage, not exclusive CPU costs. Never add the six columns or call the residual OS time. Profiler wall time is shown so perturbation is visible. Native page faults are counts, not fault service time. Device kernel duration includes VRAM traffic; it does not reveal DRAM byte volume.',
    '', 'Layers: (1) CUDA kernel union; (2) explicit memcpy/memset union; (3) launch API union; (4) scheduling/batching annotation coverage; (5) request-path annotation coverage; (6) allocation API/annotation union plus process fault counts. A missing annotation is unknown, not negligible. Copies within kernels/UVA and unmapped driver allocations are outside the explicit-copy measurement.']
for p,m in runs:
    if m.get('suite')!='prefill':continue
    if (p/'path-decomposition.json').exists():
        d=load(p/'path-decomposition.json');rendered=[]
        for r in d['profiles']:
            if 'layer_observed_union_us' not in r:continue
            l=r['layer_observed_union_us']
            rendered.append([f"{r['shape'][0]}/{r['shape'][1]}",r['batch'],fmt(r['client_window_us'],.001),*[fmt(l[k],.001) for k in ('kernel','copy','launch','scheduling','request_path','allocation')],r['minor_faults_delta'],r['major_faults_delta'],fmt(r['elementwise_complete_deletion_ceiling'])])
        if rendered:
            lines.extend(['',f"### Kineto: {p.name}, {m['precision']}",f"[Raw attribution and tool boundary]({p.relative_to(ROOT)}/path-decomposition.json); versions in the same run's environment.json."])
            table(lines,['I/O','B','profile wall ms','L1 ms','L2 ms','L3 ms','L4 coverage ms','L5 coverage ms','L6 ms','minor faults','major faults','named fusion delete ceiling x'],rendered)
    if (p/'nsys-decomposition.json').exists():
        d=load(p/'nsys-decomposition.json');rendered=[]
        for r in d['cohorts']:
            l=r['layer_observed_union_ns']
            means=r.get('engine_mean_seconds_with_exact_cohort_count',{})
            queue=next((v for k,v in means.items() if 'queue_time' in k),None)
            prefill=next((v for k,v in means.items() if 'prefill_time' in k),None)
            rendered.append([f"{r['shape'][0]}/{r['shape'][1]}",r['batch'],fmt(r['client_window_ns'],1e-6),fmt(l['kernel'],1e-6),fmt(l['copy'],1e-6),fmt(l['launch'],1e-6),fmt(l['allocation'],1e-6),fmt(queue,1000),fmt(prefill,1000),str(r['device_attribution_qualified']),fmt(r['elementwise_complete_deletion_ceiling']) if r['device_attribution_qualified'] else 'unqualified'])
        lines.extend(['',f"### Nsight Systems 2026.3.2: {p.name}, {m['precision']}",f"[CUDA completeness diagnostics, exact bytes and engine counters]({p.relative_to(ROOT)}/nsys-decomposition.json). OSRT waits overlap compute. Incomplete-CUDA rows cannot support idle/fusion conclusions."])
        lines+=['Native queue/prefill histogram means below are admitted only when count deltas equal this cohort request count. They are per-request engine intervals and overlap GPU work; they are not exclusive scheduler CPU time. Client JSON encode and SSE-parse CPU durations appear separately in the uninstrumented tables above.']
        table(lines,['I/O','B','profile wall ms','L1 ms','L2 ms','L3 ms','L6 CUDA ms','L4 mean queue ms/req','mean engine prefill ms/req','CUDA qualified','named fusion delete ceiling x'],rendered)
(RESULTS/'prefill-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
quality=[]
references={}
for p,m in runs:
    if m.get('suite')=='quality' and m.get('precision')=='bf16' and (p/'quality.json').exists():
        references.setdefault(m['backend'],p/'quality.json')
if references:
    for p,m in runs:
        if m.get('suite')!='quality' or m.get('precision')!='nvfp4' or not (p/'quality.json').exists():continue
        reference_engine=m['backend'] if m['backend'] in references else 'vllm'
        reference=references[reference_engine];base=load(reference)['records']
        candidate=load(p/'quality.json')['records'];assert len(candidate)==len(base)
        identical=matches=total=0;details=[]
        for a,b in zip(base,candidate):
            assert a['input_ids']==b['input_ids'] and a['prompt']==b['prompt']
            x=a['result']['output_ids'];y=b['result']['output_ids'];assert len(x)==len(y)==32
            same=sum(i==j for i,j in zip(x,y));matches+=same;total+=len(x);identical+=x==y
            details.append({'case':a['case'],'matched_positions':same,'equal_sequence':x==y})
        seconds=sum(x['result']['done']-x['result']['sent'] for x in candidate)
        versions=load(p/'environment.json')['versions'];engine_version=versions.get('tensorrt_llm' if m['backend']=='trtllm' else m['backend'])
        quality.append({'reference_run':reference.parent.name,'reference_engine':reference_engine,'candidate_run':p.name,'engine':m['backend'],'engine_version':engine_version,'torch_version':versions['torch'],'kv_cache_override':m.get('kv_cache_override'),
            'equal_sequences':identical,'sequences':len(candidate),'equal_token_positions':matches,'token_positions':total,
            'sequential_request_output_tokens_per_second':total/seconds,'case_results':details,
            'boundary':'12 fixed public prompts, B1 greedy, 32 outputs, includes per-request HTTP/generation wall, excludes inter-request setup. Free-generation equality is not teacher-forced error or task accuracy.'})
(RESULTS/'nvfp4-quality.json').write_text(json.dumps(quality,indent=2)+'\n')
for p,m in runs:
    if m.get('suite')!='path' or m.get('precision')!='nvfp4' or not m.get('traffic_only'):continue
    rows=load(p/'metrics.json');groups=[json.loads(line) for line in (Path(m['raw'])/'requests.jsonl').read_text().splitlines()]
    lines+=['## NVFP4 short-decode capacity point',
        '', f"g485 / modelos-vfio / RTX 5090; {m['date_utc']}; vLLM 0.32.0 / Torch 2.13.0, Qwen3-0.6B W4A4 NVFP4, explicit BF16 KV. 128 input / 32 output, B1/B16, three synchronized one-cohort repeats per batch. B1 has only three latency observations. Host CPU is physical QEMU user+system CPU, including guest/client/kernel and bracketing overhead. [Command and boundary]({p.relative_to(ROOT)}/manifest.json)."]
    rendered=[]
    for batch in (1,16):
        indices=[i for i,r in enumerate(rows) if r['batch']==batch];rs=[rows[i] for i in indices]
        ttft=[x['ttft_seconds'] for i in indices for x in groups[i]['requests']];tokens=sum(r['output_tokens'] for r in rs)
        rendered.append([batch,fmt(statistics.median(r['tokens_per_second'] for r in rs)),fmt(percentile(ttft,.5),1000),fmt(percentile(ttft,.99),1000),fmt(sum(r['host_qemu_cpu_seconds'] for r in rs)/tokens,1000),fmt(max(r['energy']['vram_used_peak_bytes'] for r in rs),1e-9)])
    table(lines,['B','output token/s','TTFT P50 ms','TTFT P99 ms','host CPU ms/out token','sampled device GB incl. KV'],rendered)
if quality:
    lines+=['## NVFP4 free-generation token equality',
        '', 'g485 / modelos-vfio / RTX 5090, 2026-11-02 UTC; engine versions per row. Twelve fixed text prompts, identical pretokenized input IDs, B1, greedy 32-output requests; 384 output tokens. Candidate W4A4 NVFP4, reference BF16; an explicit KV override is listed where used. Rate includes each request submission through response drain, excludes inter-request client setup; it is not the separate batch-capacity sweep. vLLM auto-FP8 KV loading warns of scale 1.0. Same-engine BF16 references are preferred; any cross-engine comparison is explicitly labelled. Sequence/position equality after autoregressive divergence is not a general accuracy score.',
        '', '[Full generated-ID comparison and reference runs](results/nvfp4-quality.json).']
    table(lines,['BF16 reference run','engine/version','output token/s'],[[p.parent.name,engine+'/'+load(p.parent/'environment.json')['versions']['tensorrt_llm' if engine=='trtllm' else engine],fmt(384/sum(x['result']['done']-x['result']['sent'] for x in load(p)['records']))] for engine,p in references.items()])
    table(lines,['candidate run','engine/version','reference engine','KV override','equal 32-token sequences','equal token positions','output token/s'],
        [[r['candidate_run'],r['engine']+'/'+r['engine_version'],r['reference_engine'],r.get('kv_cache_override') or 'auto (FP8 in server log)',f"{r['equal_sequences']}/{r['sequences']}",f"{r['equal_token_positions']}/{r['token_positions']}",fmt(r['sequential_request_output_tokens_per_second'])] for r in quality])
(ROOT/'prefill-matrix.md').write_text('\n'.join(lines)+'\n')
print(json.dumps({'prefill_cells':len(summary),'selected_runs':[p.name for p in selected.values()]}))
