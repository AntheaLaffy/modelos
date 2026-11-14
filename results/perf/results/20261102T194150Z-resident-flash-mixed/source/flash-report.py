#!/usr/bin/env python3
"""Render measured Flash-Next tiers, cold/warm traffic and overlapping costs."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]/'docs/perf';RESULTS=ROOT/'results'
def load(p):return json.loads(p.read_text())
def f(v,scale=1):return 'unknown' if v is None else f'{v*scale:.3f}'
def table(lines,head,rows):
    lines.extend(['','| '+' | '.join(head)+' |','|'+'|'.join(['---']*len(head))+'|'])
    lines.extend('| '+' | '.join(map(str,r))+' |' for r in rows);lines.append('')
lines=['# Flash-Next NVFP4 disk-expert streaming control: original quote 52','',
    'Quote 53 requires resident experts and cold-table disk reads. These retained runs stream experts and do not meet that corrected target; see [resident experts](resident-experts.md).','',
    'Machine: g485 / modelos-vfio / one RTX 5090 (nominal 32-GB card), Intel Core Ultra 9 285K; 2026-11-02 UTC. Each independent stock-Linux guest has 24 vCPU, **30000 MiB = 31.45728 GB RAM**, no swap. Linux 6.12.113+deb13-amd64, NVIDIA 615.78.08. Engine oom-inference 8f20d68d48fd6ca7a1155f1fe6a619216c995973, built with CUDA 13.0.88, PTX compute_120. Precision flags: NVFP4 stored experts, --dense fp8 storage, --expert-precision bf16 and --attention-precision bf16 for prefill, K8V6 KV; decode attention stays fp32, source PLE tables FP8. These flags do not assert native NVFP4 arithmetic in every kernel. This is a successful Linux capacity/offload baseline, not ModelOS.',
    '', 'Checkpoint jomcgi-org/Qwen3.8-Flash-Next-NVFP4-oominf 1b59f48e8ac1f33a59bb3ac5404a61eda5e18a6f is described by its publisher as a byte-preserving RadixArk repack. We verified repack LFS hashes, not full tensor equality against the original safetensors. [Input/build provenance](results/flash-inputs/engine.json), [model config](results/flash-inputs/config.json). All rates include chat tokenizer, prompt processing and response drain; decode-only server log rates are not substituted for end-to-end throughput. Actual prompt length comes from API usage. Each table is one real cohort per shape/cache/batch, not a tail-capacity certification.',
    '', 'Cold means **guest page cache dropped immediately before that cohort**. Only the first measured cohort after a fresh server has empty expert tier contents; later cold-page-cache cohorts retain the engine expert tier built by earlier traffic. Warm means the immediate same-prompt repeat, not guaranteed resident experts. API cached-token counts are retained. The private ext4 model disk is read-only and QEMU cache=none bypasses host page cache; the model is not accessed through 9p. O_DIRECT expert reads still issue storage reads after guest cache warming.']
summary=[]
for p in sorted(RESULTS.glob('20261102T*/manifest.json')):
    m=load(p);run=p.parent
    if m.get('suite')!='flash' or not m.get('pass') or not (run/'metrics.json').exists():continue
    rows=load(run/'metrics.json');profile=m.get('profile_tool')=='nsys';auto='export PERF_FLASH_AUTO=1' in m.get('job_script','')
    lines.extend(['',f"## {run.name}: {'instrumented' if profile else 'uninstrumented'}, CPU-expert {'auto' if auto else 'explicit 6'}",f"Machine/date/precision as above; date {m['date_utc']}. [Command]({run.relative_to(ROOT)}/server-command.json), [boundary]({run.relative_to(ROOT)}/boundary.json), [full counters]({run.relative_to(ROOT)}/metrics.json), [startup tiers]({run.relative_to(ROOT)}/startup-stats.json)."])
    rendered=[]
    for i,r in enumerate(rows):
        counts=sorted({x['usage']['prompt_tokens'] for x in r['requests']});assert len(counts)==1
        d=r['counters_delta'];cpu=d['cpu_seconds_by_thread_role'];nv=r['nvml']
        a=r['engine_stats_before']['body']['experts'];b=r['engine_stats_after']['body']['experts']
        item={'run':run.name,'row':i,'instrumented':profile,'cpu_expert_auto':auto,'input_tokens_per_request':counts[0],
            'machine':m['machine'],'date_utc':m['date_utc'],'engine_commit':'8f20d68d48fd6ca7a1155f1fe6a619216c995973',
            'precision_flags':'NVFP4 expert storage, dense FP8, expert/attention BF16 flags for prefill; decode attention FP32; K8V6 KV',
            'command_file':str(run.relative_to(ROOT)/'server-command.json'),'manifest_file':str(run.relative_to(ROOT)/'manifest.json'),
            'output_tokens_per_request':r['max_output_tokens'],'batch':r['batch'],'cache':r['cache'],
            'tokens_per_second':r['tokens_per_second'],'ttft_p50_seconds':r['ttft_p50_seconds'],
            'ttft_p99_seconds':r['ttft_p99_seconds'],'wall_seconds':r['measurement_elapsed_seconds'],
            'disk_read_bytes':d['guest_block_read_bytes'],'disk_read_bytes_per_output_token':d['guest_block_read_bytes']/r['output_tokens'],
            'disk_busy_seconds':d['guest_disk_busy_seconds'],'expert_cpu_seconds':cpu['expert'],
            'expert_records_disk_reads_delta':b['disk_reads']-a['disk_reads'],'host_computed_records_delta':b['host_computed']-a['host_computed'],
            'rss_peak_bytes':r['memory_peak']['rss_bytes'],'vram_peak_bytes':nv['vram_used_peak_bytes'],
            'nvml_gpu_util_mean_percent':nv['nvml_gpu_util_mean_percent'],
            'nvml_pcie_rx_integrated_kb':nv['pcie_rx_integrated_kb'],'nvml_pcie_tx_integrated_kb':nv['pcie_tx_integrated_kb']}
        summary.append(item)
        rendered.append([counts[0],r['batch'],r['cache'],f(r['tokens_per_second']),f(r['ttft_p50_seconds']),f(r['ttft_p99_seconds']),f(r['measurement_elapsed_seconds']),f(d['guest_block_read_bytes'],1e-9),f(item['disk_read_bytes_per_output_token'],1e-9),f(d['guest_disk_busy_seconds']),f(cpu['expert']),f(r['memory_peak']['rss_bytes'],1e-9),f(nv['vram_used_peak_bytes'],1e-9),f(nv['nvml_gpu_util_mean_percent'])])
    table(lines,['Input/16 out','B','cache','output token/s','TTFT P50 s','TTFT P99 s','wall s','block read GB','read GB/out token','disk busy s','CPU-expert core-s','sampled RSS GB','sampled device GB','coarse NVML util %'],rendered)
    lines+=['RSS maxima use 100-ms polling during traffic; device-memory maxima use 50-ms NVML polling. They can miss short transients and exclude startup. The guest physical RAM cap still applies throughout startup and traffic.']
    fio=[]
    for depth in (1,32):
        j=load(run/f'fio-qd{depth}.json')['result']['jobs'][0]['read']
        fio.append([depth,f(j['iops']),f(j['bw_bytes'],1e-6),f(j['clat_ns']['mean'],1e-3)])
    lines+=['',f"fio 3.39, same guest and model-disk path, read-only O_DIRECT 4-KiB random reads over first 4 GiB of experts.bin, 15 s per queue depth; {m['date_utc']}. These are VM/block-path measurements, not a raw-NVMe vendor number."]
    table(lines,['queue depth','IOPS','MB/s','mean completion us'],fio)
    if (run/'nsys-decomposition.json').exists():
        d=load(run/'nsys-decomposition.json');rendered=[]
        for r in d['cohorts']:
            l=r['layer_observed_union_ns'];copies=r['copies'];n=r['row']
            h2d=copies.get('1',{}).get('bytes')
            qualified=r['device_attribution_qualified']
            rendered.append([n,r['shape'][0],r['batch'],rows[n]['cache'],f(r['client_window_ns'],1e-9),f(l['kernel'],1e-9),f(l['copy'],1e-9),f(l['launch'],1e-9),f(l['allocation'],1e-9),h2d,f(h2d/rows[n]['output_tokens'],1e-9) if h2d is not None else 'unknown',qualified,f(r['all_kernel_deletion_ceiling']) if qualified else 'unqualified',f(r['elementwise_complete_deletion_ceiling']) if qualified else 'unqualified'])
        lines+=['',f"Nsight Systems 2026.3.2, same profiled cohorts: [qualified CUDA ownership and clipped intervals]({run.relative_to(ROOT)}/nsys-decomposition.json). GPU/kernel, copy, disk busy and CPU-expert core-seconds overlap and must not be added. The copy/memset time union includes every recorded direction; per-kind payload labels/bytes are in JSON. Launch/allocation unions are CPU API duration, not critical-path time. Layers 4/5 have client wall bounds and per-role CPU counters, but no exclusive engine scheduling/TCP/tokenizer duration; unknown. Kernel-internal traffic and exact memory-fault service time remain unknown."]
        lines+=['HtoD is CUPTI memcpy kind 1, with labels retained in the JSON. Its observed payload bytes exclude DtoD and memset; GB/output-token includes prefill. These are not total PCIe transaction bytes or UVA traffic. Coarse NVML util is sampled hardware utilization, not exact busy fraction.']
        table(lines,['row','input','B','cache','wall s','L1 kernel s','L2 copy/memset s','L3 launch s','L6 alloc s','observed HtoD bytes','HtoD GB/out token','CUDA qualified','all-kernel-delete ceiling x','named-fusion ceiling x'],rendered)
(ROOT/'flash-matrix.md').write_text('\n'.join(lines)+'\n')
(RESULTS/'flash-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps({'measured_cohorts':len(summary)}))
