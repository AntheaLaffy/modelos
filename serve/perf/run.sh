#!/usr/bin/env bash
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
cd "$repo"
if [ "$#" = 0 ]; then set -- vllm sglang trtllm eager; fi
# Each backend is a separate guest/run, releasing the shared GPU between runs.
status=0
for backend in "$@"; do
 if [ "$backend" = native ] || [ "$backend" = native-current ]; then
  shapes='64,1 128,128'; batches='1 16'; current=0
  if [ "$backend" = native-current ]; then shapes='64,1 128,128 512,8 1024,16 2048,32'; current=1; fi
  if [ "${PERF_SUITE:-baseline}" = prefill ]; then shapes='512,1 1024,1 2048,4 4096,1'; batches='1 4'; fi
  for shape in $shapes; do
   for batch in $batches; do
    flock /workspaces/gpu.lock env PERF_NATIVE_CURRENT="$current" PERF_NATIVE_SHAPE="$shape" PERF_NATIVE_BATCH="$batch" python3 serve/perf/native-path.py || exit 1
    if [ "$(cat /sys/bus/pci/devices/0000:02:00.0/vendor)" = 0xffff ] || [ -e /workspaces/logs/gpu-serve/GPU_NEEDS_HOST_REBOOT ]; then exit 1; fi
   done
  done
  continue
 fi
 case "$backend" in vllm|sglang|trtllm|eager|profile|megakernel|ncu|l1|llama|oominf|resident) ;; *) echo "Unknown backend: $backend" >&2; exit 2;; esac
 flock /workspaces/gpu.lock python3 serve/perf/guest.py "$backend" || status=1
 if [ "$(cat /sys/bus/pci/devices/0000:02:00.0/vendor)" = 0xffff ] || [ -e /workspaces/logs/gpu-serve/GPU_NEEDS_HOST_REBOOT ]; then exit 1; fi
done
exit "$status"
