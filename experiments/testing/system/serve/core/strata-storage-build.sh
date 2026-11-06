#!/usr/bin/env bash
# Build the existing trimmed kernel plus production block/virtio support.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
state=/workspaces/build/core-strata
base=${1:-/workspaces/build/core-parity/b1}
src=$state/storage-linux
out=$state/storage-native
export TMPDIR=$state/tmp
export PATH=/workspaces/serve/toolchain/usr/lib/llvm-19/bin:/workspaces/build/core-strata/root/usr/bin:$PATH
export LD_LIBRARY_PATH=/workspaces/serve/toolchain/usr/lib/x86_64-linux-gnu:/workspaces/build/core-strata/root/usr/lib/x86_64-linux-gnu
export BISON_PKGDATADIR=/workspaces/build/core-strata/root/usr/share/bison
export HOSTCFLAGS=-I/workspaces/serve/toolchain/usr/include
export HOSTLDFLAGS=-L/workspaces/serve/toolchain/usr/lib/x86_64-linux-gnu
mkdir -p "$TMPDIR" "$out"
exec 8>"$state/cpu-build.lock"
flock 8
if [ ! -d "$src" ]; then
 # Source data remains one copy. The installer atomically replaces its edited
 # files; Kbuild's O= keeps every generated object in the new output directory.
 cp -al "$base/linux" "$src"
fi
python3 "$repo/serve/core/strata-storage-install.py" "$src"
cp "$base/native/.config" "$out/.config"
"$src/scripts/config" --file "$out/.config" \
 -d BLOCK -d BLK_DEV -e VIRTIO -e VIRTIO_PCI -d VIRTIO_BLK -e CRC32 \
 -e MODELOS_STRATA_STORAGE -d MODELOS_NVIDIA -d MODELOS_L1 \
 -d MODELOS_SERVE -d MODELOS_L1_TCP -d MODELOS_L1_QWEN
if [ -f "$state/cpu-production/cpu-probe-data.h" ]; then
 "$src/scripts/config" --file "$out/.config" -e MODELOS_STRATA_CPU
fi
make -C "$src" O="$out" LLVM=1 olddefconfig
make -C "$src" O="$out" LLVM=1 -j2 bzImage vmlinux
python3 "$repo/kernel/audit-entry.py" "$out/vmlinux"
