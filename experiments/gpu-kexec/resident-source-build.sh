#!/bin/bash
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.."&&pwd)
base=/workspaces/kexec;src=$base/linux-stock-live;out=$base/build-stock-live
mkdir -p "$out"
cp "$base/build-stock/.config" "$out/.config"
(cd "$src";scripts/kconfig/merge_config.sh -m -O "$out" "$out/.config" "$repo/experiments/gpu-kexec/resident-source.config";make O="$out" LOCALVERSION= olddefconfig;make O="$out" LOCALVERSION= -j4 bzImage)
test "$(cat "$out/include/config/kernel.release")" = "$(cat "$base/build-stock/include/config/kernel.release")"
sha256sum "$out/arch/x86/boot/bzImage"
