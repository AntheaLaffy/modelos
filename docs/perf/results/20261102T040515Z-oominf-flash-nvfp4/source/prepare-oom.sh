#!/usr/bin/env bash
# CPU-only source/build/download preparation. Needs >300 GB on container-root NVMe.
# No shared-PVC model writes, GPU access or host cache dropping.
set -euo pipefail
base=/tmp/modelos-perf
mkdir -p "$base/engines" "$base/offload-download" "$base/disks"
source="$base/engines/oom-homelab"
if [ ! -d "$source" ]; then
 git clone --filter=blob:none --sparse https://github.com/jomcgi-org/homelab.git "$source"
 git -C "$source" sparse-checkout set projects/oom-inference
 git -C "$source" checkout 8f20d68d48fd6ca7a1155f1fe6a619216c995973
fi
test "$(git -C "$source" rev-parse HEAD)" = 8f20d68d48fd6ca7a1155f1fe6a619216c995973
export NVCC=/workspaces/build/perf/cuda/nvidia/cu13/bin/nvcc OOMINF_CUDA_ARCH=compute_120 CARGO_TARGET_DIR="$base/oom-target"
(cd "$source/projects/oom-inference"; cargo build --release --locked -p oominf -j4) > "$base/oom-build.log" 2>&1
/workspaces/venvs/perf-vllm/bin/python - <<'PY'
from huggingface_hub import snapshot_download,HfApi
import json
from pathlib import Path
repo='jomcgi-org/Qwen3.8-Flash-Next-NVFP4-oominf';revision='1b59f48e8ac1f33a59bb3ac5404a61eda5e18a6f'
info=HfApi().model_info(repo,revision=revision,files_metadata=True)
Path('/tmp/modelos-perf/flashnext-model-provenance.json').write_text(json.dumps({'repo':repo,'revision':info.sha,'files':[{'name':x.rfilename,'bytes':x.size,'lfs':str(x.lfs)} for x in info.siblings]},indent=2)+'\n')
snapshot_download(repo,revision=revision,local_dir='/tmp/modelos-perf/offload-download/flashnext.oom',max_workers=3)
PY
python3 - <<'PY'
from pathlib import Path
import subprocess,time,json
base=Path('/tmp/modelos-perf').resolve();image=base/'disks/flashnext.raw';src=base/'offload-download/flashnext.oom'
if (base/'flash-disk.json').exists():raise SystemExit('Existing prepared image retained')
assert image.resolve().is_relative_to(base) and not image.exists()
assert not list(src.rglob('*.incomplete'))
start=time.monotonic()
subprocess.run(['truncate','-s','160G',str(image)],check=True)
subprocess.run(['mkfs.ext4','-q','-F','-m','0','-T','largefile4','-d',str(src),str(image)],check=True)
receipt={'image':str(image),'logical_bytes':image.stat().st_size,'allocated_bytes':image.stat().st_blocks*512,'source':str(src),'prepare_wall_seconds':time.monotonic()-start,'cache_boundary':'QEMU cache=none; guest filesystem cache is inside guest RAM budget. No loop mount or host cache dropping.'}
(base/'flash-disk.json').write_text(json.dumps(receipt,indent=2)+'\n')
PY
python3 serve/perf/prepare-flash.py
bash serve/perf/prepare-fio.sh
