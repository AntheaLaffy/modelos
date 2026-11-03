#!/usr/bin/env bash
# CPU/network only. Large files stay on container-local storage, outside PVC.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
python=/workspaces/venvs/perf-vllm/bin/python
"$python" "$repo/serve/perf/prepare-offload.py"
base=/tmp/modelos-perf
mkdir -p "$base/llama"
cd "$base"
for asset in llama-b12032-bin-ubuntu-cuda-12.8-x64 cudart-llama-b12032-bin-ubuntu-cuda-12.8-x64; do
 curl -fL --retry 2 "https://github.com/ggml-org/llama.cpp/releases/download/b12032/$asset.tar.gz" -o "$asset.tar.gz"
 tar -xzf "$asset.tar.gz" -C llama
done
curl -fL --retry 2 https://github.com/ggml-org/llama.cpp/archive/refs/tags/b12032.tar.gz -o llama-source.tar.gz
tar -xzf llama-source.tar.gz
PYTHONPATH="$base/llama.cpp-b12032/gguf-py" "$python" llama.cpp-b12032/convert_hf_to_gguf.py \
 models/qwen3-8b --outfile models/qwen3-8b-bf16.gguf --outtype bf16
sha256sum ./*.tar.gz models/qwen3-8b-bf16.gguf > llama-assets.sha256
