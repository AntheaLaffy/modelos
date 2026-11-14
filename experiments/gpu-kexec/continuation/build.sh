#!/bin/bash
set -euo pipefail
repo=$(cd "$(dirname "$0")/../../.."&&pwd)
base=/workspaces/kexec;work=$base/continuation;src=$base/linux-modelos;out=$base/build-continuation
cmp "$repo/experiments/gpu-kexec/continuation/request.h" "$src/include/linux/modelos_dps_request.h"
python3 "$repo/experiments/gpu-kexec/continuation/prepare.py"
mkdir -p "$out" "$work/module" "$work/root" "$work/data" "$work/target"
cp "$base/build-buddy/.config" "$out/.config"
(cd "$src";scripts/kconfig/merge_config.sh -m -O "$out" "$out/.config" "$repo/experiments/gpu-kexec/continuation/receiver.config";make O="$out" olddefconfig;make O="$out" -j4 bzImage)
for name in publish.c request.h;do cp "$repo/experiments/gpu-kexec/continuation/$name" "$work/module/";done
for name in handoff.h cases.h;do cp "$repo/experiments/gpu-kexec/dps/$name" "$work/module/";done
cp "$repo/experiments/gpu-kexec/buddy/snapshot.h" "$work/module/"
echo 'obj-m += publish.o' > "$work/module/Makefile"
make -C "$base/linux-stock" O="$base/build-stock" M="$work/module" -j4 modules
cp -a "$base/dps/root/." "$work/root/"
cp "$work/module/publish.ko" "$work/root/"
gcc -O2 -Wall -Wextra -DREQUEST_LAYOUT_TAG=1 -I"$repo/experiments/gpu-kexec/dps" -I"$base/pinned-l1-inputs/serve" -I"$src/init/modelos_l1" -I"$base/repro-headers" "$repo/experiments/gpu-kexec/continuation/producer.c" -ldl -o "$work/root/dps-producer"
python3 - "$repo" "$work" <<'PY'
from pathlib import Path
import subprocess,sys
r,w=map(Path,sys.argv[1:]);s=subprocess.check_output(['git','-C',str(r),'show','4475fd0:serve/gpu-kexec/dps/init.sh'],text=True)
s=s.replace('mode=tma','mode=tma\nsplit=8;corrupt=0')
s=s.replace('dps_copy=*)mode=${arg#dps_copy=};;','dps_copy=*)mode=${arg#dps_copy=};; request_split=*)split=${arg#request_split=};; request_corrupt=1)corrupt=1;;')
s=s.replace('reserve_mem=1M:2M:modelos-dps efi=noruntime','reserve_mem=1M:2M:modelos-dps reserve_mem=2M:2M:modelos-free modelos_reclaim_buddy efi=noruntime')
s=s.replace('"$mode" /lib/firmware/dps.bin &','"$mode" /lib/firmware/dps.bin "$split" "$corrupt" &')
(w/'root/init').write_text(s)
PY
chmod +x "$work/root/init"
test ! -e "$work/root/lib/firmware/dps.bin"
(cd "$work/root";find . -print0|cpio --null -o -H newc 2>/dev/null|gzip -1) > "$work/init.cpio.gz"
test -e "$work/data/weights.bin" || ln /workspaces/megakernel/qwen3-fp16.bin "$work/data/weights.bin"
cp "$work/continuation.cubin" "$work/data/tma.cubin"
truncate -s 1536M "$work/data.ext4";mkfs.ext4 -q -F -d "$work/data" "$work/data.ext4"
cp "$out/arch/x86/boot/bzImage" "$work/target/target"
truncate -s 32M "$work/target.ext4";mkfs.ext4 -q -F -d "$work/target" "$work/target.ext4"
sha256sum "$work/init.cpio.gz" "$work/data.ext4" "$work/target.ext4" "$work/target/target" > "$work/SHA256SUMS"
