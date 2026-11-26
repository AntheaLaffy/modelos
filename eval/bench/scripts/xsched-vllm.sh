#!/usr/bin/env bash
set -euo pipefail
# Upstream v1.2.0 transparent HPF/Lv1; the disposable guest owns the service.
XSCHED=/workspaces/modelos/assets/xsched/output
mkdir -p "${XSCHED_LOG_DIRECTORY:?}" "${VLLM_RPC_BASE_PATH:?}"
if [ "${XSCHED_START_SERVER:-0}" = 1 ]; then
  setsid nohup "$XSCHED/bin/xserver" HPF 50000 > "$XSCHED_LOG_DIRECTORY/xserver.log" 2>&1 < /dev/null &
  echo $! > "$XSCHED_LOG_DIRECTORY/xserver.pid"
fi
export XSCHED_SCHEDULER=GLB XSCHED_AUTO_XQUEUE=ON XSCHED_AUTO_XQUEUE_LEVEL=1
export XSCHED_AUTO_XQUEUE_PRIORITY="${XSCHED_PRIORITY:?}"
export XSCHED_AUTO_XQUEUE_THRESHOLD=16 XSCHED_AUTO_XQUEUE_BATCH_SIZE=8
# Keep the real driver explicit so the shim's driver lookup cannot recurse.
export XSCHED_CUDA_LIB=/workspaces/downloads/nvidia-615.78.08/libcuda.so.615.78.08
# The CUDA example uses libcuda.so aliases through LD_LIBRARY_PATH.
# Avoid preloading the shim into CPU-only compiler/helper processes.
export LD_LIBRARY_PATH="$XSCHED/lib:${LD_LIBRARY_PATH:-}"
# Both unchanged engine launchers retain their CUDA graph configuration.
if [ "${XSCHED_MODEL_KIND:?}" = agent27b ]; then
  exec bash /workspaces/repository/eval/bench/scripts/vllm-27b-nvfp4-mtp-agent.sh "$@"
fi
exec bash /workspaces/repository/eval/bench/scripts/vllm-shared-timeslice.sh "$@"
