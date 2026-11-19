#!/usr/bin/env bash
set -euo pipefail
# The canonical stock runner copies this wrapper to JOB/guest.sh. Keep the
# standard engine invocation intact; all observer output goes to its job share.
capture_job_dir=$(cd -- "$(dirname -- "$0")" && pwd)
capture_config_paths=$(python3 - "$capture_job_dir/inputs.json" <<'CONFIG'
import json,sys
cfg=json.load(open(sys.argv[1]))['perf']['timeline_capture']
print(cfg['library'])
print(cfg['baseline_script'])
print(cfg.get('cache_collector',''))
from pathlib import Path
print(str(next(parent/'kernels/capture/recording' for parent in Path(cfg['baseline_script']).resolve().parents
               if (parent/'kernels/capture/recording/sitecustomize.py').is_file())) if cfg.get('python_hooks') else '')
print('1' if cfg.get('coherent_share') else '0')
print(json.dumps(cfg.get('tensors')) if cfg.get('tensors') else '')
CONFIG
)
# The stock root has no /dev/fd; Bash process substitution cannot run there.
# Assignment also propagates a config parser failure through set -e.
mapfile -t capture_paths <<< "$capture_config_paths"
if [[ "${capture_paths[4]:-0}" == 1 ]]; then
  # The dedicated existing job export must reflect host phase publications.
  # The workspace share's loose cache otherwise retains the startup contents.
  mount -t 9p -o trans=virtio,version=9p2000.L,msize=512000,cache=none job "$capture_job_dir"
fi
mkdir -p "$capture_job_dir/kernel-capture"
printf %s startup > "$capture_job_dir/kernel-capture/phase"
if [[ -n "${capture_paths[2]:-}" ]]; then
  # Observe the baseline's original cache paths without changing its command
  # or environment. This child outlives shell exec and stops with the server.
  setsid nohup python3 "${capture_paths[2]}" "$capture_job_dir/compiler-cache" "$$" > "$capture_job_dir/compiler-cache-monitor.log" 2>&1 < /dev/null &
fi
export MODELOS_KERNEL_CAPTURE="$capture_job_dir/kernel-capture"
export MODELOS_CAPTURE_TIMELINE=1
export LD_PRELOAD="${capture_paths[0]}"
export MODELOS_CAPTURE_LIBRARY="${capture_paths[0]}"
export MODELOS_TENSOR_CAPTURE_CONFIG="${capture_paths[5]:-}"
if [[ -n "${capture_paths[3]:-}" ]]; then
  export PYTHONPATH="${capture_paths[3]}${PYTHONPATH:+:$PYTHONPATH}"
  export MODELOS_GRAPH_CAPTURE=1
fi
exec /bin/bash "${capture_paths[1]}"
