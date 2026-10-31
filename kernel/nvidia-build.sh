#!/usr/bin/env bash
# Compile only: do not install modules, load modules or access a GPU.
set -euo pipefail
src=${LINUX_SRC:-/workspaces/src/linux}
out=${BUILD_ROOT:-/workspaces/build}/${1:-modelos}
nv=${NVIDIA_SRC:-/workspaces/src/open-gpu-kernel-modules}
jobs=${JOBS:-4}
if [ ! -d "$nv/.git" ]; then
    mkdir -p "$(dirname "$nv")"
    git clone --depth 1 --branch 615.78.08 https://github.com/NVIDIA/open-gpu-kernel-modules.git "$nv"
fi
test "$(git -C "$nv" rev-parse HEAD)" = 1a82fbfda8f321b056eb3568850f9316c5e465c5
if ! grep -qx CONFIG_MODULES=y "$out/.config"; then
    # Record Kbuild's real diagnostic rather than silently enabling a feature.
    make -C "$src" O="$out" M="$nv/kernel-open" modules
    exit 1
fi
make -C "$src" O="$out" -j"$jobs" modules
# Interface objects and conftests are specific to the target configuration.
make -C "$nv/kernel-open" clean SYSSRC="$src" SYSOUT="$out" \
    NV_KERNEL_MODULES='nvidia nvidia-uvm'
make -C "$nv" -j"$jobs" kernel-open/nvidia/nv-kernel.o_binary
make -C "$nv/kernel-open" -j"$jobs" modules \
    SYSSRC="$src" SYSOUT="$out" NV_KERNEL_MODULES='nvidia nvidia-uvm'
stat -c '%n %s bytes' "$nv/kernel-open/nvidia.ko" "$nv/kernel-open/nvidia-uvm.ko"
size "$nv/kernel-open/nvidia.ko" "$nv/kernel-open/nvidia-uvm.ko"
