#!/usr/bin/env bash
# Compile-only: no host kernel/driver installation and no GPU access.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
mode=${1:?stock or modelos}
case "$mode" in
 stock) pin=2ff600d29ee478d0a8d46ef8a58afb5e038fe692; remote=https://git.kernel.org/pub/scm/linux/kernel/git/stable/linux.git ;;
 modelos) pin=effd7a9450f6b75a9addda1aa70779662c58aff7; remote=https://github.com/yunwei37/linux.git ;;
 *) exit 2 ;;
esac
src=/workspaces/kexec/linux-$mode
out=/workspaces/kexec/build-$mode
if [ ! -d "$src/.git" ]; then
 mkdir -p "$src";git -C "$src" init
 git -C "$src" fetch --depth 1 "$remote" "$pin"
 git -C "$src" checkout --detach FETCH_HEAD
fi
test "$(git -C "$src" rev-parse HEAD)" = "$pin"
mkdir -p "$out"
if [ "$mode" = stock ]; then
 cp "$repo/experiments/gpu-kexec/configs/stock-producer.config" "$out/.config"
else
 git -C "$repo" show d43a0bc:kernel/configs/modelos-trim-final.config > "$out/.config"
fi
fragment=kho.config
[ "$mode" = stock ] || fragment=receiver.config
"$src/scripts/kconfig/merge_config.sh" -m -O "$out" "$out/.config" "$repo/experiments/gpu-kexec/$fragment"
make -C "$src" O="$out" olddefconfig
make -C "$src" O="$out" -j4 bzImage
