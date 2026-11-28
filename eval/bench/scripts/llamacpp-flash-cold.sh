#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
export HOME=/tmp/baseline-home TMPDIR=/tmp
mkdir -p "$HOME"
echo LLAMACPP_PROCESS_START
exec /workspaces/modelos/assets/llama.cpp/llama.cpp-1.0.0/build/bin/llama-server \
 --model /model/gguf/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf \
 --alias perf --host 0.0.0.0 --port 8000 --split-mode none \
 --gpu-layers auto --fit on --cpu-moe --flash-attn on --parallel 1 --ctx-size 4096 \
 --cache-type-k q8_0 --cache-type-v q8_0 --threads "$(nproc)" \
 --batch-size 2048 --ubatch-size 512 --ignore-eos --no-context-shift
