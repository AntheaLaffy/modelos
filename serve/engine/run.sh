#!/usr/bin/env bash
# Bounded stock-Linux experiment. Reuses the installed SGLang 0.5.23 guest.
set -euo pipefail
cd /workspaces/repository
name=${1:?run name}; variant=${2:?baseline or triton-b16}; reference=${3:-}; batches=${4:-16}; shapes=${5:-128/128}; features_csv=${6:-}
base=/workspaces/engine
mkdir -p "$base/jobs" "$base/launch" "$base/data" "$base/home"
if ! test -s "$base/data/ShareGPT.json"; then
 HF_HOME="$base/home/.cache/huggingface" HF_HUB_OFFLINE=0 /workspaces/venvs/perf-sglang/bin/python - <<'PY'
from huggingface_hub import hf_hub_download
from pathlib import Path
import shutil
p=hf_hub_download(repo_id='anon8231489123/ShareGPT_Vicuna_unfiltered',filename='ShareGPT_V3_unfiltered_cleaned_split.json',repo_type='dataset')
shutil.copyfile(p,'/workspaces/engine/data/ShareGPT.json')
PY
fi
python3 - "$name" "$variant" "$reference" "$batches" "$shapes" "$features_csv" <<'PY'
import os,shlex,sys,shutil
from pathlib import Path
name,variant,reference,batches,shapes,features_csv=sys.argv[1:]
assert name and '/' not in name and name not in ('.','..')
code=Path('/workspaces/engine/jobs')/name
code.mkdir(exist_ok=False)
for filename in ('bench.py','sitecustomize.py','certified_head.py','head_hook.py','traffic.py'):shutil.copyfile(Path('serve/engine')/filename,code/filename)
args=['/workspaces/venvs/perf-sglang/bin/python',str(code/'bench.py'),'--variant',variant,'--out','/workspaces/engine/runs/'+name,'--profile','--batches',batches,'--shapes',shapes]
if reference:args+=['--reference',reference]
features=set(features_csv.split(','))-{''}
assert features <= {'row-warp','prefill-gate','warp-b4-o','qk-stock-fma','qkv-warp','certified-head','standalone-fp8'}, features
assert not {'certified-head','standalone-fp8'} <= features, 'head hook supports a single model'
if 'row-warp' in features:args+=['--row-warp']
if 'prefill-gate' in features:args+=['--prefill-gate']
if 'qkv-warp' in features:
 assert 'row-warp' in features
 args+=['--qkv-warp']
if 'qk-stock-fma' in features:args+=['--qk-stock-fma']
if 'warp-b4-o' in features:
 assert 'row-warp' in features
 args+=['--warp-b4','o']
job='''set -euo pipefail
export PATH=/workspaces/venvs/perf-sglang/bin:/usr/bin:/bin
export LD_LIBRARY_PATH=/workspaces/venvs/perf-sglang/lib/python3.12/site-packages/nvidia/cu13/lib:/workspaces/venvs/perf-sglang/lib/python3.12/site-packages/torch/lib:/usr/lib
export HOME=/workspaces/engine/home HF_HOME=/workspaces/engine/home/.cache/huggingface TMPDIR=/tmp OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 MAX_JOBS=4
export CUDA_HOME=/workspaces/build/perf/cuda/nvidia/cu13
export PATH=$CUDA_HOME/bin:$PATH
'''
if 'certified-head' in features:job+='export ENGINE_CERTIFIED_HEAD=1\n'
if 'standalone-fp8' in features:
 window=int(os.environ.get('ENGINE_SPEC_TOKENS','5'));assert window>=2
 job+='export ENGINE_STANDALONE_FP8=1 ENGINE_SPEC_TOKENS='+str(window)+'\n'
 if os.environ.get('ENGINE_SPEC_DETERMINISTIC')=='1':job+='export ENGINE_SPEC_DETERMINISTIC=1\n'
for key in ['ENGINE_GRAPH_BUCKETS','ENGINE_GRAPH_MAX','ENGINE_NATIVE_COMPARE','ENGINE_SKIP_THROUGHPUT','ENGINE_ARRIVAL_RATES','ENGINE_INFORMATIONAL_ONLY','ENGINE_DISABLE_OVERLAP','ENGINE_QK_BATCHES']:
 if key in os.environ:job+='export '+key+'='+shlex.quote(os.environ[key])+'\n'
job+=shlex.join(args)+'\n'
Path('/workspaces/engine/jobs/'+name+'.sh').write_text(job)
PY
flock /workspaces/gpu.lock python3 serve/engine/guest.py "$name" "$base/jobs/$name.sh"
