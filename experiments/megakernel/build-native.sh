#!/usr/bin/env bash
# Build a private output from an immutable public Linux source export.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
base=/workspaces/megakernel
src=$base/linux
nv=/workspaces/src/nvidia-modelos
out=$base/native
launch=${MEGAKERNEL_L1_BUILD:-$base/dps-l1-native}
test -f "$src/Makefile"
test "$(git -C "$nv" rev-parse HEAD)" = 3751c47901dccc668830e38f8970c06788a4e314
git -C "$nv" diff --quiet HEAD --
test -f "$nv/kernel-open/nvidia/nv-kernel.o_binary"
test -f "$launch/graph.json"
python3 "$repo/experiments/megakernel/patch-native.py"
if [ ! -e "$src/drivers/modelos-nvidia" ]; then ln -s "$nv/kernel-open" "$src/drivers/modelos-nvidia"; fi
mkdir -p "$out/init/modelos_l1"
cp "$repo/serve/gpu-l1/modelos.config" "$out/.config"
"$src/scripts/config" --file "$out/.config" --enable MODELOS_L1_LAUNCH --enable MODELOS_L1_QWEN
python3 "$repo/experiments/megakernel/header-l1.py" "$launch/graph.json" "$out/init/modelos_l1/l1-launch.h"
python3 "$repo/serve/gpu-l1/image.py" golden "$repo/docs/minimal-serve/reference.json" "$out/init/modelos_l1/l1-golden.h"
python3 "$repo/serve/gpu-l1/image.py" golden "$repo/docs/gpu-serve/l1-parallel-128-reference.json" "$out/init/modelos_l1/l1-perf-golden.h"
sed -i 's/l1_/l1_perf_/g' "$out/init/modelos_l1/l1-perf-golden.h"
# Freeze the published plan; another lane's in-progress recorder output is unrelated.
git -C "$repo" show ea1679f:serve/gpu-l1/resource-trace.json > "$launch/resource-trace.json"
if [ -f "$launch/l1-core-image.h" ]; then
 cp "$launch/l1-core-image.h" "$out/init/modelos_l1/l1-image.h"
else
 python3 "$repo/serve/gpu-l1/image.py" header "$repo/serve/gpu-l1/workload-image.json" "$out/init/modelos_l1/l1-image.h" --qwen /workspaces/build/gpu-serve/qwen/image.json
fi
python3 "$repo/serve/gpu-l1/trace.py" header "$launch/resource-trace.json" "$repo/serve/gpu-l1/workload-image.json" "$out/init/modelos_l1/l1-plan.h"
make -C "$src" O="$out" LLVM=1 olddefconfig
make -C "$src" O="$out" LLVM=1 -j4 prepare
probe_flags=$(sh "$nv/kernel-open/conftest.sh" clang x86_64 "$src" "$out" build_cflags)
probe_flags+=" -I$out/drivers/modelos-nvidia -I$nv/kernel-open"
make -C "$src" O="$out" LLVM=1 -j4 NV_CFLAGS_FROM_CONFTEST="$probe_flags" drivers/modelos-nvidia/
make -C "$src" O="$out" LLVM=1 -j4 NV_CFLAGS_FROM_CONFTEST="$probe_flags" bzImage vmlinux
python3 "$repo/kernel/audit-entry.py" "$out/vmlinux" | tee "$out/entry-audit.json"
sha256sum "$out/arch/x86/boot/bzImage" "$out/vmlinux" > "$out/SHA256SUMS"
echo DPS_NATIVE_IMAGE_BUILT
