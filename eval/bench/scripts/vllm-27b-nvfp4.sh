set -eu
# Original vLLM 0.32.0, the same RadixArk checkpoint and text floor shapes.
# Quantization is read from its MIXED_PRECISION ModelOpt config: FP8 linears
# and NVFP4 W4A4 are not replaced by a different weight format.
ulimit -c 0
export VLLM_CACHE_ROOT=/workspaces/build/perf/vllm-27b-cache
export TRITON_CACHE_DIR="$VLLM_CACHE_ROOT/triton"
export TORCHINDUCTOR_CACHE_DIR="$VLLM_CACHE_ROOT/inductor"
export TORCH_EXTENSIONS_DIR="$VLLM_CACHE_ROOT/torch-extensions"
export FLASHINFER_WORKSPACE_BASE="$VLLM_CACHE_ROOT/flashinfer"
export CUDA_HOME=/workspaces/build/perf/cuda/nvidia/cu13
export PATH="/workspaces/venvs/perf-vllm/bin:$CUDA_HOME/bin:$PATH"
export MAX_JOBS=2
export VLLM_SERVER_DEV_MODE=1 VLLM_NO_USAGE_STATS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$VLLM_CACHE_ROOT" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$TORCH_EXTENSIONS_DIR" "$FLASHINFER_WORKSPACE_BASE"
# Keep the established 8B floor's context, token budget and memory
# fraction. Admission stops at the largest measured batch16: available Mamba
# blocks changed from120 in r2 to91 in r3, so a previous profile is not a
# fixed capacity for the next startup. The requested scene width remains16.
# Graph capture stops at the scene's largest batch16. Text-only
# prompts need no speculative multimodal encoder profiling/cache.
exec /workspaces/venvs/perf-vllm/bin/python -m vllm.entrypoints.openai.api_server \
  --model /local-nvme/models/qwen3.8-27b-nvfp4 --served-model-name perf \
  --host 0.0.0.0 --port 8000 --dtype bfloat16 --max-model-len 8192 \
  --max-num-seqs 16 --gpu-memory-utilization 0.85 --max-num-batched-tokens 8192 \
  --max-cudagraph-capture-size 16 --limit-mm-per-prompt '{"image":0,"video":0}' "$@"
