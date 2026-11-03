#!/usr/bin/env bash
# Reuse the accepted L1 build in an independent output tree.
set -euo pipefail
cd "$(dirname "$0")/../.."
root=/workspaces/kernels/composed
src=$root/linux
out=$root/native
nv=/workspaces/src/nvidia-modelos
mkdir -p "$root"
if [ ! -d "$src" ]; then
 cp -al /workspaces/kernels/linux "$src"
fi
if [ ! -d "$out" ]; then
 cp -a --reflink=auto /workspaces/kernels/native "$out"
 rm -f "$out/Makefile" "$out/source"
fi
python3 serve/gpu-l1/image.py header serve/gpu-l1/workload-image.json "$out/init/modelos_l1/l1-image.h"
python3 serve/gpu-l1/trace.py header serve/gpu-l1/resource-trace.json serve/gpu-l1/workload-image.json "$out/init/modelos_l1/l1-plan.h"
python3 serve/kernels/bind-compose.py "$@"
make -C "$src" O="$out" LLVM=1 olddefconfig
make -C "$src" O="$out" LLVM=1 -j4 prepare
probe_flags=$(sh "$nv/kernel-open/conftest.sh" clang x86_64 "$src" "$out" build_cflags)
probe_flags+=" -I$out/drivers/modelos-nvidia -I$nv/kernel-open"
make -C "$src" O="$out" LLVM=1 -j4 IGNORE_CC_MISMATCH=1 NV_CFLAGS_FROM_CONFTEST="$probe_flags" bzImage vmlinux
python3 kernel/audit-entry.py "$out/vmlinux" > "$root/entry-audit.json"
