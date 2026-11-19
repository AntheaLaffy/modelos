set -eu
# SGLang 0.5.23 serving Qwen3-0.6B BF16 for the floor baseline. Stock launch
# bootstrap and caches from the frozen setup (docs/osdi/plan.md section 1).
# The B128 floor wrapper selects graph coverage for its measured batch.
ulimit -c 0
# The guest root is a read-only image, and every cache keys on HOME. The
# JIT caches are PRE-MATERIALIZED: a warm-from-scratch boot captures its CUDA
# graphs in 38.92 s against the reference run's 19.28 s, which is 30 s of the
# cold start and has nothing to do with SGLang's loading. The directory is the
# reference run's own (uefi-cold-sglang-memfd-prealloc-gpu-r1, 641 MB).
COLD_CACHE=/workspaces/uefi/cold-sglang-cache-r1
export HOME="$COLD_CACHE/home" TMPDIR="$COLD_CACHE/tmp"
export TRITON_CACHE_DIR="$COLD_CACHE/triton" TORCHINDUCTOR_CACHE_DIR="$COLD_CACHE/inductor"
export XDG_CACHE_HOME="$COLD_CACHE/xdg" FLASHINFER_WORKSPACE_BASE="$COLD_CACHE"
export SGLANG_CACHE_DIR="$COLD_CACHE/sglang" SGLANG_JIT_CACHE_DIR="$COLD_CACHE/sglang/jit"
export TORCH_EXTENSIONS_DIR="$COLD_CACHE/torch-extensions"
# deep_gemm (which SGLang 0.5.23 loads for SM120) asserts on a missing CUDA
# home; this is the matched install the flashinfer build itself recorded.
export CUDA_HOME=/workspaces/build/perf/cuda/nvidia/cu13
# ninja builds SGLang's own JIT kernels and lives in the venv bin.
export PATH="/workspaces/venvs/perf-sglang/bin:$CUDA_HOME/bin:$PATH"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"
exec /workspaces/venvs/perf-sglang/bin/python -m sglang.launch_server \
  --model-path /workspaces/models/qwen3-0.6b/hf --served-model-name perf \
  --host 0.0.0.0 --port 8000 --dtype bfloat16 --context-length 8192 \
  --mem-fraction-static 0.85 --max-running-requests 128 \
  --chunked-prefill-size 8192 --cuda-graph-max-bs-decode "${MODELOS_SGLANG_DECODE_GRAPH_BATCH:-64}" \
  --enable-tokenizer-batch-encode "$@"
