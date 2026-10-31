#!/usr/bin/env bash
# Prepare only our external source trees. No installation, modules or GPU access.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
nv=${NVIDIA_SRC:-/workspaces/src/open-gpu-kernel-modules}
src=${LINUX_SRC:-/workspaces/src/linux}
if [ ! -d "$nv/.git" ]; then
    git clone --depth 1 --branch 615.78.08 https://github.com/NVIDIA/open-gpu-kernel-modules.git "$nv"
fi
test "$(git -C "$nv" rev-parse HEAD)" = 1a82fbfda8f321b056eb3568850f9316c5e465c5
for patch in "$repo"/kernel/patches/nvidia/*.patch; do
    if ! git -C "$nv" apply --reverse --check "$patch" 2>/dev/null; then
        git -C "$nv" apply --check "$patch"
        git -C "$nv" apply "$patch"
    fi
done
cp "$repo/kernel/nvidia/modelos-submit.c" "$nv/kernel-open/nvidia/modelos-submit.c"
if [ -e "$src/drivers/modelos-nvidia" ] || [ -L "$src/drivers/modelos-nvidia" ]; then
    test "$(readlink -f "$src/drivers/modelos-nvidia")" = "$(realpath "$nv/kernel-open")"
else
    ln -s "$nv/kernel-open" "$src/drivers/modelos-nvidia"
fi
# NVIDIA's core make does not notice CFLAGS changes. Require the new sectioned
# kernel RM shim as evidence that an old aggregate core object was replaced.
if [ -f "$nv/kernel-open/nvidia/nv-kernel.o_binary" ] &&
   ! readelf -SW "$nv/kernel-open/nvidia/nv-kernel.o_binary" | grep '[.]text.modelos_rm_alloc' > /dev/null; then
    make -C "$nv/src/nvidia" clean
fi
make -C "$nv" -j"${JOBS:-4}" kernel-open/nvidia/nv-kernel.o_binary

