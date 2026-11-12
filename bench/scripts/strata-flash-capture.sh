#!/usr/bin/env bash
set -euo pipefail
# Strata 0.1.45.3 serving Qwen3.8-Flash-Next, under the Codex lane's capture
# hook. The hook sets MODELOS_KERNEL_CAPTURE / MODELOS_CAPTURE_TIMELINE and
# LD_PRELOAD before exec'ing this script, so the engine's own kernel launches,
# copies, stream syncs and host steps land in $MODELOS_KERNEL_CAPTURE.
#
# The engine argv is the production one from the lifecycle scenes
# (bench/experiments/lifecycle-baselines), whose flags come from
# docs/osdi/plan.md section 1; only the pack path and port are ours.
ulimit -c 0
JOB_DIR=$(cd -- "$(dirname -- "$0")" && pwd)
OUT="$JOB_DIR/strata"
mkdir -p "$OUT" "$JOB_DIR/kernel-capture"
export HOME=/tmp/baseline-home TMPDIR=/tmp
mkdir -p "$HOME"

BUNDLE=/workspaces/modelos/assets/offload-original-worker-r2
# The raw pack arrives as the scene's data disk, mounted at its own guest path;
# read it from the job's inputs rather than baking a host path into the script.
CFG=$(python3 - "$JOB_DIR/inputs.json" <<'CONFIG'
import json,sys
cfg=json.load(open(sys.argv[1]))['perf']
disks=cfg.get('data_disks') or []
print(disks[0]['mount'] if disks and disks[0].get('mount') else (disks[0]['path'] if disks else ''))
CONFIG
)
MODEL_DISK="$CFG"
ENGINE="$BUNDLE/state/image/opt/strata/components/engine/0.1.45.3-linux-x86_64-cuda-cuda13/strata"
export LD_LIBRARY_PATH="$(dirname "$ENGINE"):${LD_LIBRARY_PATH:-/usr/lib}"

# Port and served name match what the bench client posts to.
exec "$ENGINE" \
  --pack "$MODEL_DISK/pack" \
  --native "$MODEL_DISK/gguf/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf" \
  --expert-profile "$BUNDLE/state/source/data/expert-profile.bin" \
  --expert-cache auto --prefill 512 --spec 6 --spec-min-p 0.7 \
  --mtp "$MODEL_DISK/mtp/rt" --max-context 8192 --kv int8 \
  --ple-gguf "$MODEL_DISK/gguf/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf" \
  --batch 4 --batch-max-context 8192 --batch-mtp --no-low-ram --resident-experts \
  --eos-ids 2147483647 --host 0.0.0.0 --port 8000
