#!/bin/bash
set -euo pipefail
repo=$(cd "$(dirname "$0")/../../.."&&pwd)
base=/workspaces/kexec;work=$base/dps;src=$base/linux-modelos;out=$base/build-dps
cmp "$repo/experiments/gpu-kexec/dps/handoff.h" "$src/init/modelos_dps_handoff.h"
cmp "$repo/experiments/gpu-kexec/dps/cases.h" "$src/init/modelos_dps_cases.h"
python3 "$repo/experiments/gpu-kexec/dps/prepare.py"
mkdir -p "$out"
cp "$base/build-resident/.config" "$out/.config"
(cd "$src";scripts/kconfig/merge_config.sh -m -O "$out" "$out/.config" "$repo/experiments/gpu-kexec/dps/receiver.config";make O="$out" olddefconfig;make O="$out" -j4 bzImage)
mkdir -p "$work/module" "$work/root" "$work/data" "$work/target"
for name in publish.c handoff.h cases.h;do cp "$repo/experiments/gpu-kexec/dps/$name" "$work/module/";done
echo 'obj-m += publish.o' > "$work/module/Makefile"
make -C "$base/linux-stock" O="$base/build-stock" M="$work/module" -j4 modules
cp -a "$base/gpu-root/." "$work/root/"
cp "$work/module/publish.ko" "$work/root/"
gcc -O2 -Wall -Wextra -DREQUEST_LAYOUT_TAG=1 -I"$base/pinned-l1-inputs/serve" -I"$src/init/modelos_l1" -I"$base/repro-headers" "$repo/experiments/gpu-kexec/dps/producer.c" -ldl -o "$work/root/dps-producer"
cp "$repo/experiments/gpu-kexec/dps/init.sh" "$work/root/init";chmod +x "$work/root/init"
test ! -e "$work/root/lib/firmware/dps.bin"
(cd "$work/root";find . -print0|cpio --null -o -H newc 2>/dev/null|gzip -1) > "$work/init.cpio.gz"
if [ ! -e "$work/data/weights.bin" ];then ln /workspaces/megakernel/qwen3-fp16.bin "$work/data/weights.bin";fi
for mode in tma emulated;do cp "$work/$mode/resident.cubin" "$work/data/$mode.cubin";done
truncate -s 1536M "$work/data.ext4";mkfs.ext4 -q -F -d "$work/data" "$work/data.ext4"
cp "$out/arch/x86/boot/bzImage" "$work/target/target"
truncate -s 32M "$work/target.ext4";mkfs.ext4 -q -F -d "$work/target" "$work/target.ext4"
sha256sum "$work/init.cpio.gz" "$work/data.ext4" "$work/target.ext4" "$work/target/target" > "$work/SHA256SUMS"
