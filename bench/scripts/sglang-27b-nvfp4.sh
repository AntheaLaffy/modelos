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
# The serving flags below are the 8B scene's, except the CUDA graph batch
# limit, 16, which is this scene's largest batch. With SGLang's automatic
# memory fraction the hybrid state cache does not fit (max_mamba_cache_size
# -13; bench-qwen38-27b-nvfp4-sglang-1794874596733065479). With 0.85 and
# graphs up to 64, graph instantiation ran out of GPU memory
# (bench-qwen38-27b-nvfp4-sglang-1794873812162101395). SGLang caps running
# requests at 3 here by its own state-cache sizing, and that cap is kept.
exec /workspaces/venvs/perf-sglang/bin/python -m sglang.launch_server \
  --model-path /local-nvme/models/qwen3.8-27b-nvfp4 --served-model-name perf \
  --host 0.0.0.0 --port 8000 --dtype bfloat16 --quantization modelopt_fp4 --context-length 8192 \
  --mem-fraction-static 0.85 --max-running-requests 128 \
  --chunked-prefill-size 8192 --cuda-graph-max-bs-decode 16 \
  --enable-tokenizer-batch-encode
