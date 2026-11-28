#!/usr/bin/env bash
set -euo pipefail
# Host/API observer only. Keep the accepted engine argv and kernels unchanged.
job_dir=$(cd -- "$(dirname -- "$0")" && pwd)
stage_output=$(python3 - "$job_dir/inputs.json" <<'CONFIG'
import json,sys
cfg=json.load(open(sys.argv[1]))['perf']['timeline_capture']
print(cfg['library'])
print(cfg['baseline_script'])
CONFIG
)
mapfile -t stage_paths <<< "$stage_output"
mkdir -p "$job_dir/kernel-capture"
printf %s startup-and-request-shapes > "$job_dir/kernel-capture/phase"
# Strata resolves inputs.json and model mounts relative to its script. Copying
# the already selected wrapper into this SAME job preserves that interface.
cp -- "${stage_paths[1]}" "$job_dir/m1-engine.sh"
export MODELOS_KERNEL_CAPTURE="$job_dir/kernel-capture"
export MODELOS_CAPTURE_TIMELINE=1
export LD_PRELOAD="${stage_paths[0]}"
export MODELOS_CAPTURE_LIBRARY="${stage_paths[0]}"
exec /bin/bash "$job_dir/m1-engine.sh"
