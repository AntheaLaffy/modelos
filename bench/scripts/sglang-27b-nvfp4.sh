set -eu
# SGLang 0.5.23 serving Qwen3.8-27B NVFP4 (RadixArk ModelOpt build) for the floor
# baseline (operator quote 332). Stock launch
# flags from the frozen setup (docs/osdi/plan.md section 1); only the model
# path and the port are ours.
ulimit -c 0
# The guest root is a read-only image, and every cache keys on HOME. This
# model's NVFP4 GEMMs are JIT-built by FlashInfer for SM120 on first use; 18
# CUTLASS units built at once were OOM-killed (code 137) in the 32 GiB guest
# (bench-qwen38-27b-nvfp4-sglang-1794873320237003673). HOME is therefore a
# persistent build cache on /workspaces, built once with two jobs at a time.
# The serving flags below are the 8B scene's, except that SGLang chooses its
# own static memory fraction and CUDA graph batch sizes: the 8B values (0.85
# and 64) left too little GPU memory beside 20 GB of 27B weights, and graph
# instantiation ran out of memory (bench-qwen38-27b-nvfp4-sglang-1794873812162101395).
export HOME=/workspaces/build/perf/sglang-27b-home TMPDIR=/tmp MAX_JOBS=2
mkdir -p "$HOME"
export TRITON_CACHE_DIR="$HOME/.cache/triton" TORCHINDUCTOR_CACHE_DIR="$HOME/.cache/inductor"
# deep_gemm (which SGLang 0.5.23 loads for SM120) asserts on a missing CUDA
# home; this is the matched install the flashinfer build itself recorded.
export CUDA_HOME=/workspaces/build/perf/cuda/nvidia/cu13
# ninja builds SGLang's own JIT kernels and lives in the venv bin.
export PATH="/workspaces/venvs/perf-sglang/bin:$CUDA_HOME/bin:$PATH"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"
exec /workspaces/venvs/perf-sglang/bin/python -m sglang.launch_server \
  --model-path /local-nvme/models/qwen3.8-27b-nvfp4 --served-model-name perf \
  --host 0.0.0.0 --port 8000 --dtype bfloat16 --quantization modelopt_fp4 --context-length 8192 \
  --max-running-requests 128 --chunked-prefill-size 8192 \
  --enable-tokenizer-batch-encode
