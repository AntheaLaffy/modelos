#!/usr/bin/env python3
"""CPU/network-only pinned offload assets, outside the shared Workspace PVC."""
import json
from pathlib import Path
import subprocess
import urllib.request
from huggingface_hub import snapshot_download

base=Path('/tmp/modelos-perf');base.mkdir(exist_ok=True)
revision='b968826d9c46dd6066d109eabc6255188de91218'
target=base/'models/qwen3-8b'
snapshot_download('Qwen/Qwen3-8B',revision=revision,local_dir=target,
    allow_patterns=['*.json','*.safetensors','*.txt'],max_workers=2)
files={}
for p in sorted(target.glob('*')):
    if not p.is_file():continue
    files[p.name]={'bytes':p.stat().st_size}
receipt={'model':'Qwen/Qwen3-8B','revision':revision,'files':files,
    'storage':'container local /tmp/modelos-perf; not durable Workspace PVC',
    'date_utc':subprocess.check_output(['date','-u','+%Y-%m-%dT%H:%M:%SZ'],text=True).strip()}
(base/'offload-assets.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt),flush=True)
