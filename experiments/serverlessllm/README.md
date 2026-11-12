# ServerlessLLM, measured here (12:30 order item 3)

Its cheap-load claim is the strongest realistic baseline in the many-model
experiment's table, so it has to be measured on this machine rather than quoted
from its paper.

## State: INSTALLED AND RUNNING (2026-11-12); `install.sh` is the recipe

`/workspaces/venvs/sllm312` has `sllm` and `sllm_store` importing, and
`/workspaces/venvs/sllm312/bin/sllm` runs (`start`, `deploy`, `status`,
`delete`). `install.sh` in this directory reproduces it from scratch. Four
obstacles had to be solved, each in its own way:

1. **Python 3.12** (its CMake lists 3.9-3.12 only) from the box's own 3.12.
2. **CMake 4 rejects its vendored glog** (`cmake_policy(VERSION 3.3)`):
   `CMAKE_POLICY_VERSION_MINIMUM=3.10`.
3. **`<nvml.h>` is included by `csrc/checkpoint/checkpoint.cpp` and calls
   nothing from it**; the box has no NVML header, so an empty one satisfies the
   include. Nothing about NVML is invented.
4. **`cusparse.h`** lives in the venv's own `nvidia` packages: `CPATH`.

And `CMAKE_CUDA_ARCHITECTURES=12.0`, because its list stops at 9.0.

## Earlier state (kept as the record of what failed)

- ServerlessLLM has **no PyPI release** (`pypi.org/pypi/serverlessllm` -> 404).
  It installs from `github.com/ServerlessLLM/ServerlessLLM` (main, 718 stars);
  the clone is at `/workspaces/sllm-src`, the venv at `/workspaces/venvs/sllm`
  (Python 3.13).
- Its `requirements.txt` pins `ray==2.48.0` and `serverless-llm-store`, and Ray
  2.48 has no cp313 wheel on this box, so the requirements step fails before the
  package itself is reached.
- `serverless-llm-store` (its C++/CUDA store) publishes **only**
  `serverless_llm_store-0.8.0-cp310-cp310-manylinux1_x86_64.whl` plus an sdist.
  Python 3.10 is the one version it is distributed for. Building the sdist here
  wants `CUDA_HOME` and a matching toolkit (the `nvidia/cu13` in the venvs has
  mismatched headers; `/workspaces/build/perf/cuda/nvidia/cu13` is the matched
  one the flashinfer build used), and the build did not complete.
- `pip install --no-build-isolation -e .` from the source tree does register
  `sllm` in the venv's path, so the Python side imports once its dependencies
  are present; the store is the blocker.

## Two hard limits found in its own CMakeLists (serverless_llm_store-0.8.0)

- `PYTHON_SUPPORTED_VERSIONS "3.9" "3.10" "3.11" "3.12"` — **Python 3.13 is not
  supported**, and `/workspaces/venvs/sllm` is 3.13. A 3.12 venv is required
  (the box has 3.12 via `/workspaces/venvs/perf-sglang`).
- `CUDA_SUPPORTED_ARCHS "7.0;7.5;8.0;8.6;8.9;9.0"` — **SM 12.0 (this RTX 5090)
  is not in its list**, so the build must be given
  `CMAKE_CUDA_ARCHITECTURES=12.0` explicitly or the kernels will be compiled for
  an arch the card cannot run. Its cp310 wheel is built for 9.0 and below too.

So a working build is: Python 3.12 venv, torch for 3.12, `serverless-llm-store`
from this sdist with `CMAKE_CUDA_ARCHITECTURES=12.0`, then `sllm` from source.

## The path that will work

A dedicated **Python 3.10** venv (the only version with a store wheel), then
`pip install serverless-llm-store==0.8.0` from its wheel and
`pip install -e /workspaces/sllm-src` with `--no-build-isolation`. Ray 2.48 has
cp310 wheels, so the pinned requirements resolve there.

## It must run INSIDE a guest, not on the host

`serverless-llm-store start` creates a CUDA stream at startup and dies on the
host with `cudaStreamCreate error: CUDA driver version is insufficient for CUDA
runtime version` — the host has no visible CUDA device (`nvidia-smi` absent, only
`/dev/nvidiactl`), because the RTX 5090 is passed through to the guest. So the
measurement runs the store and the loader **in the guest**, which is also where
every baseline is measured. The store's `save` did work on the host (1.2 GB
written for Qwen3-0.6B) because saving is a CPU copy.

## What to measure when it runs

1. **Load time per model**: Qwen3-0.6B (1.21 GB) and Qwen3-8B (16 GB), cold,
   from the local NVMe — the number that replaces the 3.5 GB/s paper rate in
   `experiments/headline-sim/`.
2. **Switch time**: an idle-loaded model switched in and out, since that is the
   row the many-model experiment compares against ModelOS's 36.7-340 ms wake.
3. **Per-model parked footprint**: RSS and VRAM with the model loaded but idle.

Each as a `bench` experiment (`serverlessllm-load-06b`, `-8b`, `serverlessllm-switch`)
so the table reads results lines like every other baseline.
