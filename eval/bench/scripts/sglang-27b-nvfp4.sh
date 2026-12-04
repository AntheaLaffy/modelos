set -eu
# SGLang 0.5.23 serving Qwen3.8-27B NVFP4 (RadixArk ModelOpt build) for the
# floor baseline (operator quote 332). The launch flags follow the 8B scene
# (bench/scripts/sglang-8b.sh); the differences, each with the run it came
# from:
# - --quantization modelopt_fp4, the checkpoint's own format.
# - --cuda-graph-max-bs-decode 16, the scene's largest batch. With graphs up to
#   64, graph instantiation ran out of GPU memory beside 20 GB of weights
#   (bench-qwen38-27b-nvfp4-sglang-1794873812162101395).
# - --mem-fraction-static stays 0.85. SGLang's automatic fraction leaves no
#   room for the hybrid state cache (max_mamba_cache_size -13;
#   bench-qwen38-27b-nvfp4-sglang-1794874596733065479).
# - --disable-prefill-cuda-graph: SGLang 0.5.23 also captures prefill graphs,
#   and their capture ran out of GPU memory
#   (bench-qwen38-27b-nvfp4-sglang-1794874886838746372). Decode keeps its
#   graphs; prefill runs eagerly.
# SGLang caps running requests at 3 here by its own state-cache sizing, and
# that cap is kept.
ulimit -c 0
# The guest root is a read-only image, and every cache keys on HOME. This
# model's NVFP4 GEMMs are JIT-built by FlashInfer for SM120 on first use; 18
# CUTLASS units built at once were OOM-killed (code 137) in the 32 GiB guest
# (bench-qwen38-27b-nvfp4-sglang-1794873320237003673). HOME is therefore a
# persistent build cache on /workspaces, built once with two jobs at a time.
export HOME=/workspaces/build/perf/sglang-27b-home TMPDIR=/tmp MAX_JOBS=2
mkdir -p "$HOME"
export TRITON_CACHE_DIR="$HOME/.cache/triton" TORCHINDUCTOR_CACHE_DIR="$HOME/.cache/inductor"
# deep_gemm (which SGLang 0.5.23 loads for SM120) asserts on a missing CUDA
# home; this is the matched install the flashinfer build itself recorded.
export CUDA_HOME=/workspaces/venvs/perf-sglang/lib/python3.12/site-packages/nvidia/cu13
# ninja builds SGLang's own JIT kernels and lives in the venv bin.
export PATH="/workspaces/venvs/perf-sglang/bin:$CUDA_HOME/bin:$PATH"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"
exec /workspaces/venvs/perf-sglang/bin/python -m sglang.launch_server \
  --model-path /local-nvme/models/qwen3.8-27b-nvfp4 --served-model-name perf \
  --host 0.0.0.0 --port 8000 --dtype bfloat16 --quantization modelopt_fp4 \
  --context-length 8192 --mem-fraction-static 0.85 --max-running-requests 128 \
  --chunked-prefill-size 8192 --cuda-graph-max-bs-decode 16 \
  --disable-prefill-cuda-graph \
  --enable-tokenizer-batch-encode "$@"
