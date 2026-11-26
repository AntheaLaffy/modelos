#!/usr/bin/env bash
# Finish the original FlashInfer build interrupted during 27B server readiness.
# Run on the host under the GPU lease with no guest. Reuses the server's one
# generated build and cache; serving flags and installed environments stay as-is.
set -euo pipefail
export CUDA_HOME=/workspaces/build/perf/cuda/nvidia/cu13
export PATH="/workspaces/venvs/perf-vllm/bin:$CUDA_HOME/bin:$PATH"
# The wheel compiler lacks driver stubs; use the existing toolkit for linking.
export LIBRARY_PATH="/workspaces/modelos/assets/cuda-13.5.0/lib64/stubs${LIBRARY_PATH:+:$LIBRARY_PATH}"
exec ninja -C /workspaces/build/perf/vllm-27b-cache/flashinfer/.cache/flashinfer/0.7.0.post1/120f/cached_ops/fp4_gemm_cutlass_sm120 -j1 "$@"
