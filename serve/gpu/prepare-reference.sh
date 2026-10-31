#!/usr/bin/env bash
# Ordinary Linux reference artifacts only. Never loads a host driver.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
build=/workspaces/build/gpu-serve/reference
nv=/workspaces/src/nvidia-stock
package=/workspaces/downloads/nvidia-615.78.08
kversion=6.12.113+deb13-amd64
mkdir -p "$build" /workspaces/downloads /workspaces/src /workspaces/venvs
if [ ! -d "$nv/.git" ]; then
 git clone --depth 1 --branch 615.78.08 https://github.com/NVIDIA/open-gpu-kernel-modules.git "$nv"
fi
test "$(git -C "$nv" rev-parse HEAD)" = 1a82fbfda8f321b056eb3568850f9316c5e465c5
make -C "$nv" -j4 kernel-open/nvidia/nv-kernel.o_binary
# Debian splits source headers and generated output headers into two trees.
make -C "$nv/kernel-open" -j4 modules \
 SYSSRC=/usr/src/linux-headers-6.12.113+deb13-common \
 SYSOUT=/usr/src/linux-headers-6.12.113+deb13-amd64 NV_KERNEL_MODULES='nvidia nvidia-uvm'
if [ ! -d "$package" ]; then
 curl -fL --retry 3 -o /workspaces/downloads/NVIDIA-Linux-x86_64-615.78.08.run \
  https://us.download.nvidia.com/XFree86/Linux-x86_64/615.78.08/NVIDIA-Linux-x86_64-615.78.08.run
 sh /workspaces/downloads/NVIDIA-Linux-x86_64-615.78.08.run --extract-only --target "$package"
fi
if [ ! -d /workspaces/venvs/gpu-serve ]; then python3 -m venv /workspaces/venvs/gpu-serve; fi
/workspaces/venvs/gpu-serve/bin/pip install nvidia-cuda-nvcc-cu12==12.9.86
ptxas=$(find /workspaces/venvs/gpu-serve -type f -path '*/bin/ptxas' | head -1)
"$ptxas" -arch=sm_120 "$repo/serve/gpu/smoke.ptx" -o "$build/smoke.cubin"
gcc -O2 -Wall -Wextra "$repo/serve/gpu/reference.c" -ldl -o "$build/reference"
root="$build/root"
mkdir -p "$root"/{bin,dev,proc,sys,usr/lib,lib/firmware/nvidia/615.78.08}
cp /bin/busybox "$root/bin/busybox"
for app in sh mount cat echo sleep poweroff insmod mknod awk; do ln -sf busybox "$root/bin/$app"; done
cp "$nv/kernel-open/nvidia.ko" "$nv/kernel-open/nvidia-uvm.ko" "$build/reference" "$build/smoke.cubin" "$root/"
cp "$package"/firmware/*.bin "$root/lib/firmware/nvidia/615.78.08/"
cp "$package/libcuda.so.615.78.08" "$package/libnvidia-gpucomp.so.615.78.08" "$root/usr/lib/"
ln -sf libcuda.so.615.78.08 "$root/usr/lib/libcuda.so.1"
ln -sf libnvidia-gpucomp.so.615.78.08 "$root/usr/lib/libnvidia-gpucomp.so.1"
while IFS= read -r dep; do
 if [ -f "$dep" ]; then cp --parents "$dep" "$root"; fi
done < <(ldd "$build/reference" "$package/libcuda.so.615.78.08" "$package/libnvidia-gpucomp.so.615.78.08" | grep -oE '/[^ ()]+' | sort -u)
# The stock nvidia module references DRM core even without nvidia-drm.
xz -dc /lib/modules/"$kversion"/kernel/drivers/gpu/drm/drm.ko.xz > "$root/drm.ko"
cp "$repo/serve/gpu/reference-init.sh" "$root/init"
chmod +x "$root/init"
(cd "$root" && find . -print0 | cpio --null -o -H newc 2>/dev/null | gzip -1) > "$build/init.cpio.gz"
sha256sum /boot/vmlinuz-"$kversion" "$nv/kernel-open/nvidia.ko" "$nv/kernel-open/nvidia-uvm.ko" "$build/smoke.cubin" "$build/init.cpio.gz" > "$build/SHA256SUMS"
echo REFERENCE_IMAGE_READY
