#!/usr/bin/env bash
# Reference-only build/package. No GPU access or host driver installation.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../../.." && pwd)
mode=${1:-smoke}
case "$mode" in smoke|qwen|device|optim|parallel) ;; *) echo 'usage: prepare.sh smoke|qwen|device' >&2;exit 2;;esac
build=/workspaces/build/gpu-serve/launch
cuda=${CUDA_HOME:-/workspaces/venvs/perf-sglang/lib/python3.12/site-packages/nvidia/cu13}
nv=/workspaces/src/nvidia-stock
schemas=/workspaces/build/gpu-serve/l1
mkdir -p "$build/$mode"
test -f "$schemas/alloc-sizes.h" && test -f "$schemas/uvm-sizes.h"
"$cuda/bin/nvcc" --cubin -arch=sm_120 -O3 --fmad=false "$repo/serve/gpu-l1/launch/smoke.cu" -o "$build/launch-smoke.cubin"
if [ "$mode" = device ];then
 "$cuda/bin/nvcc" --cubin -rdc=true -arch=sm_120 -O3 "$repo/serve/gpu-l1/launch/device-graph.cu" -o "$build/device-graph.cubin"
 "$cuda/bin/nvcc" --device-link --cubin -arch=sm_120 "$build/device-graph.cubin" -L"$cuda/lib" -lcudadevrt -o "$build/device-graph-linked.cubin"
fi
if [ "$mode" = optim ];then "$cuda/bin/nvcc" --cubin -arch=sm_120 -O3 --fmad=false --ptxas-options=-v "$repo/serve/gpu-l1/launch/optim.cu" -o "$build/launch-optim.cubin";fi
python3 "$repo/serve/gpu-l1/launch/make-qwen.py" --repo "$repo" --out "$build"
python3 "$repo/serve/gpu-l1/image.py" golden "$repo/docs/minimal-serve/reference.json" "$build/launch-golden.h"
gcc -O2 -Wall -Wextra -I"$cuda/include" -I"$build" "$repo/serve/gpu-l1/launch/reference.c" -ldl -o "$build/launch-reference"
gcc -shared -fPIC -O2 -Wall -Wextra -pthread "$repo/serve/gpu-l1/recorder.c" -ldl \
 -I"$schemas" -I"$nv/src/common/sdk/nvidia/inc" -I"$nv/kernel-open/common/inc" \
 -I"$nv/kernel-open/nvidia-uvm" -I"$nv/src/nvidia/arch/nvalloc/unix/include" -o "$build/recorder.so"
if [ ! -d "$build/root" ];then cp -a /workspaces/build/gpu-serve/reference/root "$build/root";fi
cp "$build/launch-reference" "$build/launch-smoke.cubin" "$build/launch-qwen.cubin" "$build/recorder.so" "$build/root/"
if [ "$mode" = parallel ];then python3 "$repo/serve/gpu-l1/launch/parallel.py";cp "$build/parallel.cubin" "$build/root/";fi
if [ "$mode" = optim ];then cp "$build/launch-optim.cubin" "$build/root/";fi
for module in netfs 9pnet 9pnet_virtio 9p;do cp "/workspaces/build/perf/init-root/$module.ko" "$build/root/";done
if [ "$mode" = device ];then cp "$build/device-graph-linked.cubin" "$build/root/";fi
cp "$repo/serve/gpu-l1/launch/init.sh" "$build/root/init"
chmod +x "$build/root/init"
(cd "$build/root" && find . -print0 | cpio --null -o -H newc 2>/dev/null | gzip -n -1) > "$build/$mode-init.cpio.gz"
ln -sfn "../$mode-init.cpio.gz" "$build/$mode/init.cpio.gz"
sha256sum "$build/launch-reference" "$build/launch-smoke.cubin" "$build/launch-qwen.cubin" "$build/recorder.so" "$build/$mode-init.cpio.gz" > "$build/$mode/SHA256SUMS"
echo "L1_LAUNCH_REFERENCE_READY mode=$mode"
