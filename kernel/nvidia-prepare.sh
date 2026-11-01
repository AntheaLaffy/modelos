#!/usr/bin/env bash
# Prepare only our external source trees. No installation, modules or GPU access.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
nv=${NVIDIA_SRC:-/workspaces/src/open-gpu-kernel-modules}
src=${LINUX_SRC:-/workspaces/src/linux}
source "$repo/kernel/sources.env"
if [ ! -d "$nv/.git" ]; then
    git clone --no-checkout --depth 1 --branch "$NVIDIA_BRANCH" "$NVIDIA_URL" "$nv"
    git -C "$nv" fetch --depth 1 "$NVIDIA_URL" "$NVIDIA_COMMIT"
    git -C "$nv" checkout --detach "$NVIDIA_COMMIT"
fi
if [ "$(git -C "$nv" rev-parse HEAD)" != "$NVIDIA_COMMIT" ]; then
    echo "NVIDIA HEAD differs from kernel/sources.env; preserve edits and select $NVIDIA_COMMIT explicitly." >&2
    exit 1
fi
if ! git -C "$nv" diff --quiet HEAD --; then
    echo "Building local tracked NVIDIA edits on pinned HEAD (development build)." >&2
fi
if [ -e "$src/drivers/modelos-nvidia" ] || [ -L "$src/drivers/modelos-nvidia" ]; then
    test "$(readlink -f "$src/drivers/modelos-nvidia")" = "$(realpath "$nv/kernel-open")"
else
    ln -s "$nv/kernel-open" "$src/drivers/modelos-nvidia"
fi
if ! command -v "${PTXAS:-ptxas}" >/dev/null; then
    echo "SM120 fixture build needs ptxas (tested 12.9.86); export PTXAS=/absolute/path/to/ptxas." >&2
    exit 1
fi
# NVIDIA's core make does not notice CFLAGS changes. Require the new sectioned
# kernel RM shim as evidence that an old aggregate core object was replaced.
if [ -f "$nv/kernel-open/nvidia/nv-kernel.o_binary" ] &&
   ! readelf -SW "$nv/kernel-open/nvidia/nv-kernel.o_binary" | grep '[.]text.modelos_rm_alloc' > /dev/null; then
    make -C "$nv/src/nvidia" clean
fi
make -C "$nv" -j"${JOBS:-4}" kernel-open/nvidia/nv-kernel.o_binary

