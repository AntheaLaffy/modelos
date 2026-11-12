#!/usr/bin/env bash
set -euo pipefail
# The canonical stock runner copies this wrapper to JOB/guest.sh. Keep the
# standard vLLM invocation intact; all observer output goes to its job share.
capture_job_dir=$(cd -- "$(dirname -- "$0")" && pwd)
mapfile -t capture_paths < <(python3 - "$capture_job_dir/inputs.json" <<'CONFIG'
import json,sys
cfg=json.load(open(sys.argv[1]))['perf']['timeline_capture']
print(cfg['library'])
print(cfg['baseline_script'])
CONFIG
)
mkdir -p "$capture_job_dir/kernel-capture"
export MODELOS_KERNEL_CAPTURE="$capture_job_dir/kernel-capture"
export MODELOS_CAPTURE_TIMELINE=1
export LD_PRELOAD="${capture_paths[0]}"
exec /bin/bash "${capture_paths[1]}"
