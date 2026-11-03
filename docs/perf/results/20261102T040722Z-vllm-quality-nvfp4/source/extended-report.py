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
    '', 'Warm engine, fresh independently sampled input IDs, loopback HTTP/SSE, tokenizer excluded. Each cell has three uninstrumented repeats of 16 requests; closed-loop batches include final response drain. Prompt-token/s is input tokens divided by complete cell wall time. 2048/4 includes three decode steps; output=1 performs prefill plus first-token sampling. TTFT P50/P99 are pooled across the 48 individual requests, not percentiles of per-repeat percentiles. B4 is offered concurrency, not a promise that every engine step packs all four requests. This is not a cold model-load measurement.']
selected={};summary=[]
for p,m in runs:
    if m.get('suite')!='prefill' or m.get('profile_tool')=='nsys' or not (p/'metrics.json').exists():continue
    key=(m['backend'],m.get('precision','bf16'))
    if key in selected:continue
    selected[key]=p
    environment=load(p/'environment.json');versions=environment['versions'];version=versions.get({'trtllm':'tensorrt_llm'}.get(m['backend'],m['backend']))
    lines.extend(['',f"## {m['backend']} {version}, {key[1]}; {m['date_utc']}",f"[Manifest/config]({p.relative_to(ROOT)}/manifest.json), [environment]({p.relative_to(ROOT)}/environment.json), [server command]({p.relative_to(ROOT)}/server-command.json). GPU/host shape and date as above; precision {key[1]}."])
    rows=load(p/'metrics.json');raw=Path(m['raw'])/'requests.jsonl'
    requests={r['row']:r['requests'] for r in map(json.loads,raw.read_text().splitlines())} if raw.exists() else {}
    rendered=[]
    for shape in sorted({(r['prompt_tokens'],r['requested_output_tokens'],r['batch']) for r in rows}):
        indices=[i for i,r in enumerate(rows) if (r['prompt_tokens'],r['requested_output_tokens'],r['batch'])==shape]
        rs=[rows[i] for i in indices];ts=[r['ttft_seconds'] for i in indices for r in requests.get(i,[]) if r.get('ttft_seconds') is not None]
        assert all(r['errors']==0 for r in rs)
        item={'run':p.name,'backend':m['backend'],'precision':key[1],'shape':shape[:2],'batch':shape[2],
            'prompt_tokens_per_second_median':statistics.median(r['prefill_prompt_tokens_per_second'] for r in rs),
            'output_tokens_per_second_median':statistics.median(r['tokens_per_second'] for r in rs),
            'ttft_p50_seconds':percentile(ts,.5),'ttft_p99_seconds':percentile(ts,.99),
            'vram_used_peak_bytes':max((r['energy'].get('vram_used_peak_bytes') or 0 for r in rs),default=0) or None}
        summary.append(item)
        rendered.append([f'{shape[0]}/{shape[1]}',shape[2],fmt(item['prompt_tokens_per_second_median']),fmt(item['output_tokens_per_second_median']),fmt(item['ttft_p50_seconds'],1000),fmt(item['ttft_p99_seconds'],1000),fmt(item['vram_used_peak_bytes'],1e-9)])
    table(lines,['Input/output','B','prompt token/s','output token/s','TTFT P50 ms','TTFT P99 ms','peak device GB incl. KV'],rendered)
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
            rendered.append([f"{r['shape'][0]}/{r['shape'][1]}",r['batch'],fmt(r['client_window_ns'],1e-6),fmt(l['kernel'],1e-6),fmt(l['copy'],1e-6),fmt(l['launch'],1e-6),fmt(l['allocation'],1e-6),str(r['device_attribution_qualified']),fmt(r['elementwise_complete_deletion_ceiling'])])
        lines.extend(['',f"### Nsight Systems 2026.3.2: {p.name}, {m['precision']}",f"[CUDA completeness diagnostics, exact bytes and engine counters]({p.relative_to(ROOT)}/nsys-decomposition.json). OSRT waits overlap compute. Incomplete-CUDA rows cannot support idle/fusion conclusions."])
        table(lines,['I/O','B','profile wall ms','L1 ms','L2 ms','L3 ms','L6 CUDA ms','CUDA qualified','named fusion delete ceiling x'],rendered)
(ROOT/'prefill-matrix.md').write_text('\n'.join(lines)+'\n')
(RESULTS/'prefill-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps({'prefill_cells':len(summary),'selected_runs':[p.name for p in selected.values()]}))
