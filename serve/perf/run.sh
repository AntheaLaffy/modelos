#!/usr/bin/env bash
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
cd "$repo"
if [ "$#" = 0 ]; then set -- vllm sglang trtllm eager; fi
# Each backend is a separate guest/run, releasing the shared GPU between runs.
status=0
for backend in "$@"; do
 case "$backend" in vllm|sglang|trtllm|eager|profile|megakernel|ncu|l1) ;; *) echo "Unknown backend: $backend" >&2; exit 2;; esac
 flock /workspaces/gpu.lock python3 serve/perf/guest.py "$backend" || status=1
 if [ "$(cat /sys/bus/pci/devices/0000:02:00.0/vendor)" = 0xffff ] || [ -e /workspaces/logs/gpu-serve/GPU_NEEDS_HOST_REBOOT ]; then exit 1; fi
done
exit "$status"
