#!/usr/bin/env bash
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
python3 "$repo/serve/perf/prepare-native.py"
src=/tmp/modelos-perf/native-linux
nv=/tmp/modelos-perf/native-nvidia
out=/tmp/modelos-perf/native-build
make -C "$nv" -j4 kernel-open/nvidia/nv-kernel.o_binary
make -C "$src" O="$out" LLVM=1 olddefconfig
make -C "$src" O="$out" LLVM=1 -j4 prepare
probe_flags=$(sh "$nv/kernel-open/conftest.sh" clang x86_64 "$src" "$out" build_cflags)
probe_flags+=" -I$out/drivers/modelos-nvidia -I$nv/kernel-open"
make -C "$src" O="$out" LLVM=1 -j4 NV_CFLAGS_FROM_CONFTEST="$probe_flags" drivers/modelos-nvidia/
make -C "$src" O="$out" LLVM=1 -j4 NV_CFLAGS_FROM_CONFTEST="$probe_flags" bzImage vmlinux
python3 "$repo/kernel/audit-entry.py" "$out/vmlinux" > /tmp/modelos-perf/native-entry-audit.json
sha256sum "$out/arch/x86/boot/bzImage" "$out/vmlinux" "$out/.config" > /tmp/modelos-perf/native-artifacts.sha256
