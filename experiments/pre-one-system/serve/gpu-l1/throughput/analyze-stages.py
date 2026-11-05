#!/usr/bin/env python3
"""Independent token checks and boundary-specific CUDA kernel ablations."""
import json,re,statistics,hashlib
from pathlib import Path
R=Path(__file__).resolve().parents[3];D=R/'docs/gpu-serve';refs=json.loads((R/'docs/minimal-serve/reference.json').read_text())['cases']+json.loads((D/'l1-parallel-128-reference.json').read_text())['cases'];stages={}
for stage in ['baseline','attention','normfusion','barrier','splitk','tensor','prefill-exact','cg','tree','cg64','tree64','tree64-reduce','selected-pool']:
 p=D/f'l1-throughput-{stage}-reference-result.json'
 if not p.exists():continue
 m=json.loads(p.read_text());s=(D/f'l1-throughput-{stage}-reference-boot.log').read_text()
 if not m['reference_pass']:continue
 tokens=re.findall(r'GRAPH_QWEN_TOKEN case=(\d+) index=(\d+) got=(\d+) expected=(\d+)',s);assert len(tokens)==448
 for c,i,got,want in tokens:assert int(got)==int(want)==refs[int(c)]['output_ids'][int(i)]
 times=[tuple(map(int,x)) for x in re.findall(r'THROUGHPUT_CUDA_STEP case=(\d+) position=(\d+) inputs=(\d+) output=(\d+) cpu_ns=(\d+) submit_ns=(\d+) gpu_ns=(\d+) measured=(\d+)',s)]
 out={}
 for label,selected in [('five_prompt_decode',[t for t in times if t[0]<5 and t[1]>=t[2]]),('128_decode',[t for t in times if t[0]==5 and t[1]>=128]),('128_prefill',[t for t in times if t[0]==5 and t[1]<128])]:
  out[label]={'gpu_work_ms_mean':statistics.mean(t[6] for t in selected)/1e6,'gpu_work_ms_sum':sum(t[6] for t in selected)/1e6,'host_window_ms_mean':statistics.mean(t[4] for t in selected)/1e6,'samples':len(selected)}
 stages[stage]={'pass':True,'golden_tokens':448,'measurements':out,'raw_directory':m['raw_directory'],'trace_sha256':m['trace_sha256'],'recording':m.get('recording',True)}
torch=json.loads((D/'l1-throughput-torch-control.json').read_text());control={}
for dtype in torch['results']:
 for group,cases in [('five_prompts',dtype['runs'][:5]),('128',dtype['runs'][5:])]:
  ms=[t for c in cases for t in c['decode_gpu_ms']];control[dtype['dtype']+'/'+group]={'mean_gpu_ms':statistics.mean(ms),'samples':len(ms),'equal_cases':sum(c['equal'] for c in cases),'cases':len(cases),'correct_tokens':sum(sum(a==b for a,b in zip(c['output_ids'],c['reference_ids'])) for c in cases)}
result={'pass':True,'conditions':'stock driver 615.78.08, RTX5090, 8GiB/4vCPU, exclusive flock; unlocked clocks; one checked pass per cubin; kernel globaltimer, no TCP; CUDA synchronize host window, logs outside window','stages':stages,'torch_control':control,'torch_conditions':'HF eager model with StaticCache256, SDPA, decode captured in CUDA Graph, TF32 disabled; prefill/input-position-mask updates and token readback outside the per-step event window; cache lengths restored after warm-up/capture','limits':['GPU-work controls are not end-to-end serving throughput','FP32 is the accepted arithmetic; BF16 timing is contextual because some token sequences differ','faster kernels alone do not establish an OS advantage']};(D/'l1-throughput-kernel-stages.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'torch':control,'stages':{k:v['measurements']['128_decode']['gpu_work_ms_mean'] for k,v in stages.items()}},indent=2))
