set -eu
# vLLM 0.32.0 serving Qwen3-0.6B BF16 for the floor baseline. The engine is the
# release build; only the port and the model path are ours.
ulimit -c 0
# The guest root is a read-only image: every cache lives under /tmp.
# One HOME and one cache tree, exactly as the working two-copy run had: flashinfer
# and vLLM both key their caches on HOME, and splitting them forces a JIT rebuild
# (which needs nvcc, absent from the guest).
export HOME=/tmp/baseline-home TMPDIR=/tmp
mkdir -p "$HOME"
unset XDG_CACHE_HOME TRITON_CACHE_DIR TORCHINDUCTOR_CACHE_DIR FLASHINFER_WORKSPACE_BASE FLASHINFER_CUBIN_DIR
export TRITON_CACHE_DIR="$HOME/.cache/triton" TORCHINDUCTOR_CACHE_DIR="$HOME/.cache/inductor"
export FLASHINFER_WORKSPACE_BASE="$HOME/.cache/flashinfer"
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$FLASHINFER_WORKSPACE_BASE"
# flashinfer JIT-builds its sampling kernels on first use, which needs nvcc on
# PATH and ninja. The working 0.6B run set neither: it found nvcc through the
# venv's own bin (nvidia/cu13) and built against the same headers. Do exactly
# that, with no CUDA_HOME, which is what made the headers mismatch.
# The working 0.6B flashinfer build used this CUDA install (its build.ninja
# records cuda_home=/workspaces/build/perf/cuda/nvidia/cu13), whose nvcc and
# headers match. The venv's own nvidia/cu13 has nvcc too but mismatched
# headers ("CUDA compiler and CUDA toolkit headers are incompatible").
export CUDA_HOME=/workspaces/build/perf/cuda/nvidia/cu13
# ninja builds flashinfer's JIT module and lives in the venv's bin too.
export PATH="/workspaces/venvs/perf-vllm/bin:$CUDA_HOME/bin:$PATH"
# The SGLang bench client flushes the prefix cache before each case through
# vLLM's /reset_prefix_cache, which exists only in dev mode.
export VLLM_SERVER_DEV_MODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1 VLLM_NO_USAGE_STATS=1
exec /workspaces/venvs/perf-vllm/bin/python -m vllm.entrypoints.openai.api_server \
  --model /workspaces/models/qwen3-0.6b/hf --served-model-name perf \
  --host 0.0.0.0 --port 8000 --dtype bfloat16 --max-model-len 8192 \
  --max-num-seqs 128 --gpu-memory-utilization 0.85 --max-num-batched-tokens 8192
