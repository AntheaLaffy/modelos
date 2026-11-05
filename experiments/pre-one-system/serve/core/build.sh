#!/usr/bin/env bash
# Build in lane-private source/output trees. Reuse the qualified L1 image inputs.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
src=${1:?Usage: build.sh PRIVATE_LINUX_CHECKOUT [OUTPUT] [QUALIFIED_L1_BUILD]}
out=${2:-/workspaces/build/core-kernel}
base=${3:-/workspaces/build/gpu-serve/modelos-l1-efi}
src=$(realpath "$src");mkdir -p "$out";out=$(realpath "$out")
test "$src" != /workspaces/src/linux-serve
test "$out" != "$(realpath "$base")"
python3 "$repo/serve/core/sync-kernel.py" "$src"
mkdir -p "$out/init/modelos_l1"
cp "$base/.config" "$out/.config"
cp "$base"/init/modelos_l1/*.h "$out/init/modelos_l1/"
nv=/workspaces/src/nvidia-modelos
if [ ! -e "$src/drivers/modelos-nvidia" ];then ln -s "$nv/kernel-open" "$src/drivers/modelos-nvidia";fi
test "$(readlink -f "$src/drivers/modelos-nvidia")" = "$nv/kernel-open"
make -C "$src" O="$out" LLVM=1 olddefconfig
make -C "$src" O="$out" LLVM=1 -j4 prepare
flags=$(sh "$nv/kernel-open/conftest.sh" clang x86_64 "$src" "$out" build_cflags)
flags+=" -I$out/drivers/modelos-nvidia -I$nv/kernel-open"
make -C "$src" O="$out" LLVM=1 -j4 NV_CFLAGS_FROM_CONFTEST="$flags" drivers/modelos-nvidia/
make -C "$src" O="$out" LLVM=1 -j4 NV_CFLAGS_FROM_CONFTEST="$flags" bzImage vmlinux
python3 "$repo/kernel/audit-entry.py" "$out/vmlinux"
