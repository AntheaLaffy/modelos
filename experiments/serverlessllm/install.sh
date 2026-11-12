#!/bin/bash
# ServerlessLLM on g485, built from source. Its store has no wheel for Python
# 3.12 or for SM 12.0 (the RTX 5090), so this is the exact recipe that works.
# Verified 2026-11-12: `sllm start|deploy|status` all run afterwards.
set -euo pipefail
VENV=/workspaces/venvs/sllm312
SRC=/workspaces/sllm-src
STORE=/tmp/serverless_llm_store-0.8.0
CUDA=/workspaces/build/perf/cuda/nvidia/cu13     # matched nvcc + headers
NV=/workspaces/venvs/sllm312/lib/python3.12/site-packages/nvidia

# 1. Python 3.12 (the store supports 3.9-3.12 only), from the box's own 3.12.
/workspaces/build/perf/python/cpython-3.12.16-linux-x86_64-gnu/bin/python3.12 -m venv "$VENV"
"$VENV/bin/python" -m pip install -q --upgrade pip setuptools wheel setuptools_scm \
  cmake ninja pybind11 grpcio grpcio-tools
"$VENV/bin/python" -m pip install -q torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126

# 2. The store, from its sdist, compiled for SM 12.0.
#    - CMake 4 rejects its vendored glog's `cmake_policy(VERSION 3.3)`:
#      CMAKE_POLICY_VERSION_MINIMUM=3.10.
#    - csrc/checkpoint/checkpoint.cpp includes <nvml.h> and calls nothing from
#      it; the box has no NVML header, so an empty one satisfies the include.
#    - cusparse.h lives in the venv's nvidia packages, hence CPATH.
mkdir -p /tmp/stubinc
printf '/* empty: checkpoint.cpp includes nvml.h and calls nothing from it */\n' > /tmp/stubinc/nvml.h
cd /tmp && curl -sLO https://files.pythonhosted.org/packages/source/s/serverless_llm_store/serverless_llm_store-0.8.0.tar.gz \
  && tar xzf serverless_llm_store-0.8.0.tar.gz
cd "$STORE" && rm -rf build _deps
env CUDA_HOME="$CUDA" PATH="$CUDA/bin:$VENV/bin:$PATH" \
    CMAKE_CUDA_ARCHITECTURES=12.0 CMAKE_POLICY_VERSION_MINIMUM=3.10 \
    CPATH="/tmp/stubinc:$NV/cusparse/include:$NV/cublas/include:$NV/cusolver/include" \
    LIBRARY_PATH="$NV/cusparse/lib:$NV/cublas/lib" \
    "$VENV/bin/python" -m pip install --no-build-isolation --no-deps .

# 3. The ServerlessLLM package and its runtime deps.
git clone --depth 1 https://github.com/ServerlessLLM/ServerlessLLM "$SRC" 2>/dev/null || true
"$VENV/bin/python" -m pip install -q ray==2.48.0 fastapi==0.115.12 uvicorn==0.23.1 \
  click requests openai==1.52.0 pydantic==2.11.5 GPUtil speedtest-cli python-multipart \
  numpy transformers accelerate
cd "$SRC" && "$VENV/bin/python" -m pip install --no-build-isolation --no-deps -e .
"$VENV/bin/python" -c "import sllm, sllm_store; print('serverlessllm', sllm.__file__)"
"$VENV/bin/sllm" --help
