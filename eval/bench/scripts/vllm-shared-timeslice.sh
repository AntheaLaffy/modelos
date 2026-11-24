#!/usr/bin/env bash
set -euo pipefail
# The lifecycle scene starts two copies of this script, one GPU, separate
# ports/IPC paths and fixed memory shares. CUDA's normal scheduling applies.
ulimit -c 0
unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY CUDA_MPS_ACTIVE_THREAD_PERCENTAGE
export VLLM_SERVER_DEV_MODE=1 VLLM_NO_USAGE_STATS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1 MAX_JOBS=2
export CUDA_HOME=/workspaces/build/perf/cuda/nvidia/cu13
export PATH="/workspaces/venvs/perf-vllm/bin:$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="/workspaces/venvs/perf-vllm/lib/python3.12/site-packages/nvidia/cu13/lib:/workspaces/venvs/perf-vllm/lib/python3.12/site-packages/torch/lib:${LD_LIBRARY_PATH:-}"
mkdir -p "${HOME:?}" "${TMPDIR:-/tmp}"
exec /workspaces/venvs/perf-vllm/bin/python -m vllm.entrypoints.openai.api_server \
  --served-model-name perf --host 0.0.0.0 --dtype bfloat16 \
  --max-model-len 8192 --max-num-seqs 128 --max-num-batched-tokens 8192 "$@"
