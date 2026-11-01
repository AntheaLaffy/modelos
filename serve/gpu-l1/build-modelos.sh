#!/usr/bin/env bash
# Build the trim lane's pinned public forks with firmware, without a guest.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
source "$repo/kernel/sources.env"
# L1 consumer atop the trim fork; do not change the trim lane source manifest.
LINUX_COMMIT=b643c40bb
NVIDIA_COMMIT=3751c47901dccc668830e38f8970c06788a4e314
src=/workspaces/src/linux-serve
nv=/workspaces/src/nvidia-modelos
out=${L1_KERNEL_BUILD:-/workspaces/build/gpu-serve/modelos-l1-efi}
for item in linux nvidia; do
 if [ "$item" = linux ]; then url=$LINUX_URL; branch=$LINUX_BRANCH; commit=$LINUX_COMMIT; path=$src;
 else url=$NVIDIA_URL; branch=$NVIDIA_BRANCH; commit=$NVIDIA_COMMIT; path=$nv; fi
 if [ ! -d "$path/.git" ]; then
  git clone --no-checkout --depth 1 --branch "$branch" "$url" "$path"
  git -C "$path" fetch --depth 1 "$url" "$commit"
  git -C "$path" checkout --detach "$commit"
 fi
 test "$(git -C "$path" rev-parse HEAD)" = "$(git -C "$path" rev-parse "$commit")"
done
export LINUX_SRC=$src NVIDIA_SRC=$nv JOBS=4 LLVM=1
"$repo/kernel/nvidia-prepare.sh"
mkdir -p "$out"
cp "$repo/kernel/configs/modelos-trim-core-gpu.config" "$out/.config"
firmware='nvidia/615.78.08/gsp_ga10x.bin nvidia/615.78.08/ucodes_ga10x.bin nvidia/615.78.08/gsp_tu10x.bin nvidia/615.78.08/ucodes_tu10x.bin'
"$src/scripts/config" --file "$out/.config" --enable MODELOS_L1 --enable EFI --enable EFI_STUB --enable RELOCATABLE --disable EFI_MIXED \
 --set-str EXTRA_FIRMWARE "$firmware" \
 --set-str EXTRA_FIRMWARE_DIR /workspaces/build/gpu-serve/reference/root/lib/firmware
make -C "$src" O="$out" olddefconfig
make -C "$src" O="$out" -j4 prepare
# conftest.sh changes into its source directory, so relative -I$(obj) fails
# in a clean out-of-tree build. Keep the fork unchanged; supply absolute paths.
probe_flags=$(sh "$nv/kernel-open/conftest.sh" clang x86_64 "$src" "$out" build_cflags)
probe_flags+=" -I$out/drivers/modelos-nvidia -I$nv/kernel-open"
make -C "$src" O="$out" -j4 NV_CFLAGS_FROM_CONFTEST="$probe_flags" drivers/modelos-nvidia/
make -C "$src" O="$out" -j4 NV_CFLAGS_FROM_CONFTEST="$probe_flags" bzImage vmlinux
cp "$out/.config" "$repo/serve/gpu-l1/modelos.config"
sha256sum "$out/arch/x86/boot/bzImage" "$out/vmlinux" > "$out/SHA256SUMS"
echo L1_MODEL_OS_IMAGE_BUILT
