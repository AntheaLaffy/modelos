#!/usr/bin/env bash
set -euo pipefail
# The canonical stock runner copies this wrapper to JOB/guest.sh. Keep the
# standard vLLM invocation intact; all observer output goes to its job share.
capture_job_dir=$(cd -- "$(dirname -- "$0")" && pwd)
capture_config_paths=$(python3 - "$capture_job_dir/inputs.json" <<'CONFIG'
import json,sys
cfg=json.load(open(sys.argv[1]))['perf']['timeline_capture']
print(cfg['library'])
print(cfg['baseline_script'])
print(cfg.get('cache_collector',''))
CONFIG
)
# The stock root has no /dev/fd; Bash process substitution cannot run there.
# Assignment also propagates a config parser failure through set -e.
mapfile -t capture_paths <<< "$capture_config_paths"
mkdir -p "$capture_job_dir/kernel-capture"
if [[ -n "${capture_paths[2]:-}" ]]; then
  # Observe the baseline's original cache paths without changing its command
  # or environment. This child outlives shell exec and stops with the server.
  setsid nohup python3 "${capture_paths[2]}" "$capture_job_dir/compiler-cache" "$$" > "$capture_job_dir/compiler-cache-monitor.log" 2>&1 < /dev/null &
fi
export MODELOS_KERNEL_CAPTURE="$capture_job_dir/kernel-capture"
export MODELOS_CAPTURE_TIMELINE=1
export LD_PRELOAD="${capture_paths[0]}"
exec /bin/bash "${capture_paths[1]}"
