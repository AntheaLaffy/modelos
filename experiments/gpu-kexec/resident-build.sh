#!/bin/bash
# Private tree must contain the separately published Linux resident commit.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
base=/workspaces/kexec;src=$base/linux-modelos;out=$base/build-resident;work=$base/resident
mkdir -p "$out" "$work/module" "$work/root" "$work/disk"
cmp "$repo/experiments/gpu-kexec/resident.h" "$src/init/modelos_resident.h"
cp "$base/build-modelos/.config" "$out/.config"
(cd "$src";scripts/kconfig/merge_config.sh -m -O "$out" "$out/.config" "$repo/experiments/gpu-kexec/resident.config";make O="$out" olddefconfig;make O="$out" -j4 bzImage)
cp "$repo/experiments/gpu-kexec/resident.h" "$repo/experiments/gpu-kexec/resident-publish.c" "$work/module/"
printf 'obj-m += resident-publish.o\n' > "$work/module/Makefile"
make -C "$base/linux-stock" O="$base/build-stock" M="$work/module" -j4 modules
cp -a "$base/gpu-root/." "$work/root/"
cp "$work/module/resident-publish.ko" "$work/root/"
gcc -O2 -Wall -Wextra -DREQUEST_LAYOUT_TAG=1 -I"$base/pinned-l1-inputs/serve" -I"$src/init/modelos_l1" -I"$base/repro-headers" "$repo/experiments/gpu-kexec/resident-prepare.c" -ldl -o "$work/root/resident-prepare"
cp "$repo/experiments/gpu-kexec/resident-init.sh" "$work/root/init";chmod +x "$work/root/init"
for name in rename sync;do ln -sf busybox "$work/root/bin/$name";done
test ! -e "$work/root/lib/firmware/resident.bin"
(cd "$work/root";find . -print0|cpio --null -o -H newc 2>/dev/null|gzip -1) > "$work/init.cpio.gz"
cp "$out/arch/x86/boot/bzImage" "$work/disk/target"
truncate -s 32M "$work/target.ext4"
mkfs.ext4 -q -F -d "$work/disk" "$work/target.ext4"
sha256sum "$work/init.cpio.gz" "$work/target.ext4" "$work/disk/target" > "$work/SHA256SUMS"
