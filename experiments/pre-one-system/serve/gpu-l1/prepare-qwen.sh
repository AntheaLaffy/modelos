#!/usr/bin/env bash
# CPU-only download/export outside the guest. Does not touch a GPU or service.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
venv=/workspaces/venvs/qwen-serve
if [ ! -x "$venv/bin/python" ]; then python3 -m venv "$venv"; fi
"$venv/bin/pip" install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0
"$venv/bin/pip" install transformers==4.51.3 safetensors numpy
export HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=120 OMP_NUM_THREADS=4
"$venv/bin/python" - "$repo" <<'PY'
import sys,json
from pathlib import Path
repo=Path(sys.argv[1]);sys.path.insert(0,str(repo/'serve'))
import prepare_model as m
from huggingface_hub import snapshot_download
m.ROOT.mkdir(parents=True,exist_ok=True)
r='c1899de289a04d12100db370d81485cdf75e47ca'
snapshot=Path(snapshot_download('Qwen/Qwen3-0.6B',revision=r,local_dir=m.ROOT/'hf',allow_patterns=['*.json','*.safetensors','*.txt','*.jinja','LICENSE']))
f=m.export(snapshot/'model.safetensors',json.loads((snapshot/'config.json').read_text()))
sha=m.sha256(f);golden=json.load(open(repo/'docs/minimal-serve/reference.json'))
assert sha==golden['flat_sha256'],(sha,golden['flat_sha256'])
print('QWEN_FLAT_MATCH',f,f.stat().st_size,sha,flush=True)
PY
