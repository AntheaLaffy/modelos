#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
export HOME=/tmp/baseline-home TMPDIR=/tmp
mkdir -p "$HOME"
exec /workspaces/modelos/assets/llama.cpp/llama.cpp-1.0.0/build/bin/llama-server \
  --model /local-nvme/models/gguf/unsloth/Qwen3-0.6B-GGUF/Qwen3-0.6B-BF16.gguf \
  --alias perf --host 0.0.0.0 --port 8000 \
  --gpu-layers all --split-mode none --flash-attn on \
  --parallel 128 --ctx-size 65536 --batch-size 2048 --ubatch-size 512 \
  --threads "$(nproc)" --ignore-eos --no-context-shift --cache-ram 0
