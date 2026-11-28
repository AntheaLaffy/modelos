#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
export HOME=/tmp/baseline-home TMPDIR=/tmp
mkdir -p "$HOME"
# One global KV pool keeps the recorded long prompts admissible at five slots.
# Explicit context is retained by fit; CUDA layer placement can spill to RAM.
echo LLAMACPP_PROCESS_START
exec /workspaces/modelos/assets/llama.cpp/llama.cpp-1.0.0/build/bin/llama-server \
 --model /local-nvme/models/gguf/rafaelsobek/Qwen3.8-27B-NVFP4-GGUF/Qwen3.8-27B-NVFP4.gguf \
 --alias perf --host 0.0.0.0 --port 8000 --split-mode none \
 --gpu-layers auto --fit on --flash-attn on \
 --parallel "${MODELOS_LLAMA_SLOTS:-5}" --kv-unified --ctx-size "${MODELOS_LLAMA_CTX:-262144}" \
 --cache-type-k q8_0 --cache-type-v q8_0 --batch-size 2048 --ubatch-size 512 \
 --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-type-k q8_0 --spec-draft-type-v q8_0 \
 --threads "$(nproc)" --ignore-eos --no-context-shift
