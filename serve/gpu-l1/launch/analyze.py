#!/usr/bin/env python3
"""Summarize native same-arithmetic launch samples; preserve clock limitations."""
import collections,hashlib,json,re,statistics
from pathlib import Path
repo=Path(__file__).resolve().parents[3];report=repo/'docs/gpu-serve'
manifest=json.loads((report/'l1-launch-bench-result.json').read_text());text=(report/'l1-launch-bench.log').read_text()
assert manifest['pass'] and manifest['launch_bench_pass'] and manifest['after']['0000:02:00.0']['vendor']=='0x10de'
assert manifest['qemu_exit']==0 and 'L1_RM_FREE status=0x00000000' in text
assert '-initrd' not in manifest['command'] and 'L1_RM_CONTEXT cpl=0 mm=none' in text
samples=[];groups=collections.defaultdict(list)
for line in text.splitlines():
 if 'L1_LAUNCH_SAMPLE ' not in line:continue
 d=dict(re.findall(r'(\w+)=([^ ]+)',line.split('L1_LAUNCH_SAMPLE ')[1]));d={k:v if k=='mode' else int(v) for k,v in d.items()}
 assert d['output']==d['expected']==16566 and d['position']==32 and d['gpu_launch_valid']==1
 assert d['gpu_work_ns']<=d['gpu_span_ns'] and d['gpu_gap_ns']==d['gpu_span_ns']-d['gpu_work_ns']
 samples.append(d);groups[d['mode']].append(d)
assert len(samples)==120 and set(groups)=={'finite','graph','persistent','graph_persistent'}
summary={}
for mode,rows in groups.items():
 assert len(rows)==30 and {r['round'] for r in rows}=={0,1,2}
 assert all(sum(r['round']==i for r in rows)==10 for i in range(3))
 for r in rows:assert r['hardware_launches']==int(mode in ('finite','graph'))
 q=lambda field:sorted(r[field] for r in rows)
 summary[mode]={'samples':30,'mean_step_ms':statistics.mean(q('total_ns'))/1e6,'p50_step_ms':statistics.median(q('total_ns'))/1e6,
  'p99_observed_step_ms':q('total_ns')[-1]/1e6,'decode_steps_per_second':1e9/statistics.mean(q('total_ns')),
  'median_host_submit_us':statistics.median(q('host_submit_ns'))/1000,
  'median_gpu_fe_to_sm_us':statistics.median(q('gpu_launch_ns'))/1000,
  'mean_gpu_work_ms':statistics.mean(q('gpu_work_ns'))/1e6,'median_gpu_node_gap_us':statistics.median(q('gpu_gap_ns'))/1000,
  'cpu_minus_gpu_duration_us_range':[min(q('residual_ns'))/1000,max(q('residual_ns'))/1000],
  'round_mean_ms':[statistics.mean(r['total_ns'] for r in rows if r['round']==i)/1e6 for i in range(3)]}
result={'pass':True,'workload':'Qwen3-0.6B BF16 weights/FP32 arithmetic; one CTA/32 threads, fixed position 32; all outputs checked',
 'conditions':{'guest_mib':manifest['guest_mib'],'vcpus':manifest['vcpus'],'gpu_exclusive_flock':True,'clock_control':'unlocked DVFS','warmup':'32 actual graph prefix steps; same prefix reused','rounds':3,'samples_per_round_per_mode':10,'mode_order':'rotate starting mode across rounds','command_memory':'1 MiB coherent RM system memory'},
 'interpretation':{'d':'software graph-node interpreter inside a persistent kernel; not device-side cudaGraphLaunch',
 'gpu_launch':'FE semaphore timestamp to first SM marker, measured in one GPU clock domain for finite/graph; persistent has no per-step hardware launch',
 'kernel_partition':'finite wraps all arithmetic in one kernel; graph has embed/layers/head nodes; codegen differences remain despite identical arithmetic',
 'duration_clocks':'CPU kvm-clock and GPU globaltimer have observable rate skew; negative CPU-minus-GPU residuals are retained, not interpreted as negative transport latency',
 'performance_scope':'fixed-position decode microbenchmark; not end-to-end serving or SLO qualification',
 'selection':'persistent and graph_persistent tie at this resolution; no measured benefit of adding graph interpretation; dominant differences are GPU body work'},
 'modes':summary,'samples':samples,'manifest_sha256':hashlib.sha256((report/'l1-launch-bench-result.json').read_bytes()).hexdigest()}
(report/'l1-launch-mechanisms.json').write_text(json.dumps(result,indent=2)+'\n')
for mode,row in summary.items():print(mode,'step_ms=%.6f steps/s=%.6f host_us=%.3f fe_to_sm_us=%.3f'%(row['mean_step_ms'],row['decode_steps_per_second'],row['median_host_submit_us'],row['median_gpu_fe_to_sm_us']))
print('L1_MATCHED_LAUNCH_ANALYSIS_PASS samples=120')
