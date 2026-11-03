#!/usr/bin/env bash
# One stock guest, with separate timing and hardware-counter measurements.
set -euo pipefail
cd /workspaces/repository
name=${1:?unique run name}; batch=${2:-16}; engine=${3:-accepted}
python3 - "$name" "$batch" "$engine" <<'PY'
import shlex, shutil, sys
from pathlib import Path
name=sys.argv[1]; batch=int(sys.argv[2]); engine=sys.argv[3]
assert batch in (16,32,64) and engine in ("accepted","stock")
assert name and '/' not in name and name not in ('.','..')
base=Path('/workspaces/engine'); code=base/'jobs'/name
code.mkdir(exist_ok=False)
for f in ['sitecustomize.py','account_step.py']:shutil.copyfile(Path('serve/engine')/f,code/f)
if engine=='accepted':shutil.copyfile(base/'runs/sg-qkvwarp-b16-suite/qknorm_rope_stock_fma.cuh',code/'qknorm_rope_stock_fma.cuh')
prefix=(base/'jobs'/('sg-qkvwarp-b16-suite.sh'if engine=='accepted'else'sg-stock-high-r1.sh')).read_text().splitlines()[:-1]
run=base/'runs'/name
env={
 'ENGINE_MM':'triton-b16-exhaustive','ENGINE_ROW_WARP':'1',
 'ENGINE_PREFILL_GATE':'1','ENGINE_WARP_B4':'o','ENGINE_QKV_WARP':'1',
 'ENGINE_QK_STOCK_FMA':'1','ENGINE_QK_HEADER':str(code/'qknorm_rope_stock_fma.cuh'),
 'PYTHONPATH':str(code)+':/workspaces/engine/vendor/cutedsl',
 'TORCHINDUCTOR_CACHE_DIR':str(base/'cache/inductor'),'TRITON_CACHE_DIR':str(base/'cache/triton')}
if engine=='stock':
 env={k:v for k,v in env.items()if not k.startswith('ENGINE_')}
 env['ENGINE_MM']='baseline'
prefix += ['ulimit -c 0','cd /workspaces/repository']
prefix += ['export '+k+'='+shlex.quote(v)for k,v in env.items()]
args=['/workspaces/venvs/perf-sglang/bin/python',str(code/'account_step.py'),
 '--model-path','/workspaces/models/qwen3-0.6b/hf','--dtype','bfloat16',
 '--context-length','8192','--mem-fraction-static','0.85','--max-running-requests','128',
 '--chunked-prefill-size','8192','--attention-backend','triton',
 '--triton-attention-num-kv-splits','2','--cuda-graph-bs-decode','1','4','16',
 '--batch-size',str(batch),'--input-len','128','--output-len','128',
 '--profile','--profile-stage','decode']
if engine=='stock':
 i=args.index('--triton-attention-num-kv-splits');args=args[:i]+args[i+2:]
 i=args.index('--cuda-graph-bs-decode');args=args[:i+4]+['64']+args[i+4:]
timing=args+['--profile-activities','CPU','GPU','--profile-start-step','0','--profile-steps','127',
 '--profile-prefix',str(run/'kineto'),'--result-filename',str(run/'kineto-result.jsonl')]
ncu='/workspaces/build/perf/ncu/opt/nvidia/nsight-compute/2026.3.1/ncu'
profile=args+['--profile-activities','CUDA_PROFILER','--profile-start-step','64','--profile-steps','1',
 '--result-filename',str(run/'counter-result.jsonl')]
job='\n'.join(prefix)+'\n'+shlex.join(timing)+'\n'
job+=shlex.quote(ncu)+' --query-metrics > '+shlex.quote(str(run/'metrics-available.txt'))+'\n'
job+='''metrics=$(PYTHONPATH= /usr/bin/python3 - '''+shlex.quote(str(run/'metrics-available.txt'))+''' <<'METRICS'
from pathlib import Path
import sys
s=Path(sys.argv[1]).read_text()
names=['dram__bytes_op_read.sum','dram__bytes_op_write.sum','gpu__time_duration.sum']
for n in ['sm__throughput.avg.pct_of_peak_sustained_elapsed','dram__throughput.avg.pct_of_peak_sustained_elapsed','sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed']:
 if n.split('.')[0] in s:names.append(n)
print(','.join(names))
METRICS
)
'''
job+=shlex.quote(ncu)+' --target-processes all --profile-from-start off --replay-mode application --graph-profiling node --clock-control none --cache-control none --metrics "$metrics" --csv --log-file '+shlex.quote(str(run/'nodes.csv'))+' '+shlex.join(profile)+'\n'
job+='echo ENGINE_ACCOUNT_CAPTURE_DONE\n'
(base/'jobs'/(name+'.sh')).write_text(job)
PY
flock /workspaces/gpu.lock python3 serve/engine/guest.py "$name" "/workspaces/engine/jobs/$name.sh"
