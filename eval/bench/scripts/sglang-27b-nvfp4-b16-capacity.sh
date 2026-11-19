#!/bin/bash
set -eu
# One B16 capacity check requested by the coordinator on 2026-11-19 13:45 UTC.
# Official Qwen3.8 cookbook: disabled radix cache uses one state per request;
# an explicit Mamba pool pin is concurrency times states per request.
# https://github.com/sgl-project/sglang/blob/main/docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx
# Closed measurements flush prefixes before each case. Keep FP32 recurrent
# state, weights, kernels, context and memory fraction from the original launch.
exec /bin/bash /workspaces/repository/eval/bench/scripts/sglang-27b-nvfp4.sh \
  --disable-radix-cache --max-mamba-cache-size 16
