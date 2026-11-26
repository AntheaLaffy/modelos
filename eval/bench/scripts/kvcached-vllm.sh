#!/usr/bin/env bash
set -euo pipefail
# Prism's upstream plugin, on its author-supported vLLM 0.30.0 environment. Each
# lifecycle backend supplies its own model, port and IPC namespace. kvcached
# owns KV allocation; do not pass a static gpu-memory-utilization fraction.
# https://github.com/ovg-project/kvcached/tree/v0.1.6
ulimit -c 0
export ENABLE_KVCACHED=true KVCACHED_AUTOPATCH=1
export VLLM_SERVER_DEV_MODE=1 VLLM_NO_USAGE_STATS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1 MAX_JOBS=2
export CUDA_HOME=/workspaces/build/perf/cuda/nvidia/cu13
export PATH="/workspaces/venvs/perf-kvcached-vllm030/bin:/workspaces/venvs/perf-vllm/bin:$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="/workspaces/venvs/perf-vllm/lib/python3.12/site-packages/nvidia/cu13/lib:/workspaces/venvs/perf-vllm/lib/python3.12/site-packages/torch/lib:${LD_LIBRARY_PATH:-}"
mkdir -p "${HOME:?}" "${TMPDIR:-/tmp}"
exec /workspaces/venvs/perf-kvcached-vllm030/bin/python -m vllm.entrypoints.openai.api_server \
  --served-model-name perf --host 0.0.0.0 --dtype bfloat16 \
  --max-model-len 8192 --max-num-seqs 128 --max-num-batched-tokens 8192 "$@"
