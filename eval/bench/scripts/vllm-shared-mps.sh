#!/usr/bin/env bash
set -euo pipefail
# Same two resident vLLM deployments as the time-slice scene. Backend zero
# starts the stock driver-matched controller; both inherit its private pipe.
# The controller lives for this disposable guest, which owns no other jobs.
# https://docs.nvidia.com/deploy/mps/latest/quick-start.html
ulimit -c 0
MPS=/workspaces/downloads/nvidia-615.78.08
export CUDA_MPS_PIPE_DIRECTORY=/run/modelos-baseline-mps
export CUDA_MPS_LOG_DIRECTORY="${MPS_LOG_DIRECTORY:?}"
export PATH="$MPS:/workspaces/venvs/perf-vllm/bin:/workspaces/build/perf/cuda/nvidia/cu13/bin:$PATH"
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
if [ "${MPS_START_DAEMON:-0}" = 1 ]; then
  "$MPS/nvidia-cuda-mps-control" -d
fi
export VLLM_SERVER_DEV_MODE=1 VLLM_NO_USAGE_STATS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1 MAX_JOBS=2
export CUDA_HOME=/workspaces/build/perf/cuda/nvidia/cu13
export LD_LIBRARY_PATH="/workspaces/venvs/perf-vllm/lib/python3.12/site-packages/nvidia/cu13/lib:/workspaces/venvs/perf-vllm/lib/python3.12/site-packages/torch/lib:/usr/lib:${LD_LIBRARY_PATH:-}"
mkdir -p "${HOME:?}" "${TMPDIR:-/tmp}"
exec /workspaces/venvs/perf-vllm/bin/python -m vllm.entrypoints.openai.api_server \
  --served-model-name perf --host 0.0.0.0 --dtype bfloat16 \
  --max-model-len 8192 --max-num-seqs 128 --max-num-batched-tokens 8192 "$@"
