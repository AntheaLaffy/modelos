set -eu
# TensorRT-LLM 1.2.1 (trtllm-serve, pytorch backend) for Qwen3-0.6B BF16, the
# C++-executor control. Flags and environment are the frozen baseline's
# (serve/eval/baselines.py engine=="trtllm"), and every cache is under /tmp
# because the guest root is read-only.
ulimit -c 0
export HOME=/tmp/baseline-home TMPDIR=/tmp
mkdir -p "$HOME"
VENV=/workspaces/venvs/perf-trtllm
LIBS="$VENV/lib/python3.12/site-packages"
export CUDA_HOME=/workspaces/build/perf/cuda/nvidia/cu13
export PATH="$CUDA_HOME/bin:$VENV/bin:/usr/bin:/bin"
export LD_LIBRARY_PATH="/workspaces/build/perf/mpi/usr/lib/x86_64-linux-gnu:$LIBS/tensorrt_libs:$LIBS/tensorrt_llm/libs:$LIBS/nvidia/nccl/lib:$LIBS/nvidia/nvshmem/lib:$LIBS/nvidia/cu13/lib:$LIBS/torch/lib:/usr/lib"
export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
export PRTE_ALLOW_RUN_AS_ROOT=1 PRTE_ALLOW_RUN_AS_ROOT_CONFIRM=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1
cat > /tmp/trt-options.yaml <<'YAML'
cuda_graph_config:
  enable_padding: true
  max_batch_size: 128
kv_cache_config:
  enable_block_reuse: false
  free_gpu_memory_fraction: 0.85
YAML
exec "$VENV/bin/trtllm-serve" /workspaces/models/qwen3-0.6b/hf \
  --host 0.0.0.0 --port 8000 --backend pytorch \
  --max_batch_size 128 --max_num_tokens 8192 --max_seq_len 8192 \
  --free_gpu_memory_fraction 0.85 --enable_chunked_prefill \
  --extra_llm_api_options /tmp/trt-options.yaml
