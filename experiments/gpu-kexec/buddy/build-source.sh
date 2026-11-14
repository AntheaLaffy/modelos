#!/bin/bash
set -euo pipefail
repo=$(cd "$(dirname "$0")/../../.."&&pwd)
base=/workspaces/kexec;src=$base/linux-stock-buddy;out=$base/build-stock-buddy
mkdir -p "$out"
cp "$base/build-stock-live/.config" "$out/.config"
(cd "$src";scripts/kconfig/merge_config.sh -m -O "$out" "$out/.config" "$repo/experiments/gpu-kexec/buddy/source.config";make O="$out" LOCALVERSION= olddefconfig;make O="$out" LOCALVERSION= -j4 bzImage)
test "$(cat "$out/include/config/kernel.release")" = 6.18.57
