#!/usr/bin/env bash
# Full guest-only NVIDIA 615.78.08 plus explicit test instrumentation.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
base=/workspaces/kexec
src="$base/linux-stock"; out="$base/build-stock"; nv="$base/nvidia-stock"
stock_pin=1a82fbfda8f321b056eb3568850f9316c5e465c5
patch_pin=84953c21eafc8daa24fa341caa9627a98789aaaf
patch_tree="$base/nvidia-publish"
# build.sh checks an existing producer checkout rather than changing its source.
"$repo/experiments/gpu-kexec/build.sh" stock
if [ ! -d "$nv/.git" ]; then
 git clone --no-checkout https://github.com/NVIDIA/open-gpu-kernel-modules.git "$nv"
 git -C "$nv" checkout --detach "$stock_pin"
fi
test "$(git -C "$nv" rev-parse HEAD)" = "$stock_pin"
if [ ! -d "$patch_tree/.git" ]; then
 git clone --no-checkout --depth 1 --branch modelos/615.78.08 https://github.com/yunwei37/open-gpu-kernel-modules.git "$patch_tree"
fi
git -C "$patch_tree" cat-file -e "$patch_pin^" 2>/dev/null || git -C "$patch_tree" fetch --depth 2 origin "$patch_pin"
git -C "$patch_tree" diff "$patch_pin^" "$patch_pin" > "$base/producer-public.patch"
if git -C "$nv" apply --check "$base/producer-public.patch"; then
 git -C "$nv" apply "$base/producer-public.patch"
else
 git -C "$nv" apply --reverse --check "$base/producer-public.patch"
fi
make -C "$nv" -j4 modules SYSSRC="$src" SYSOUT="$out" NV_KERNEL_MODULES='nvidia nvidia-uvm'
mkdir -p "$base/payload-module"
cp "$repo/experiments/gpu-kexec/producer.c" "$repo/experiments/gpu-kexec/request-producer.c" "$base/payload-module/"
cp "$base/linux-modelos/init/modelos_l1/payload.h" "$base/linux-modelos/init/modelos_l1/request.h" "$base/payload-module/"
printf 'obj-m += producer.o request-producer.o\n' > "$base/payload-module/Makefile"
make -C "$src" O="$out" modules_prepare
cp "$out/vmlinux.symvers" "$out/Module.symvers"
make -C "$src" O="$out" M="$base/payload-module" modules
