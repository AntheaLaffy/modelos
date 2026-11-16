set -eu
# SGLang 0.5.23 serving Qwen3.8-27B NVFP4 (RadixArk ModelOpt build) for the floor
# baseline (operator quote 332). Stock launch
# flags from the frozen setup (docs/osdi/plan.md section 1); only the model
# path and the port are ours.
ulimit -c 0
# The guest root is a read-only image, and every cache keys on HOME.
export HOME=/tmp/baseline-home TMPDIR=/tmp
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
  --mem-fraction-static 0.85 --max-running-requests 128 \
  --chunked-prefill-size 8192 --cuda-graph-max-bs-decode 64 \
  --enable-tokenizer-batch-encode
