#!/usr/bin/env bash
# Prepare only guest artifacts; no GPU, mounts, host driver or host binding changes.
set -euo pipefail
export PATH=/usr/sbin:/sbin:$PATH
repo=$(cd "$(dirname "$0")/../.." && pwd)
base=/workspaces/kexec
output=${KEXEC_PACK_DIR:-$base}
root="$base/gpu-root"
mkdir -p "$root"/{bin,dev,proc,sys,payload,usr/lib,lib/firmware/nvidia/615.78.08} "$output/disk-files"
cp /bin/busybox "$root/bin/"
for x in sh mount mkdir insmod mknod poweroff echo cat awk sleep; do ln -sf busybox "$root/bin/$x"; done
cp /sbin/kexec "$root/bin/"
cp "$base/payload-module/producer.ko" "$base/payload-module/request-producer.ko" "$root/"
test -x "$root/request-reference"
cp "$base/nvidia-stock/kernel-open/nvidia.ko" "$base/nvidia-stock/kernel-open/nvidia-uvm.ko" "$root/"
package=/workspaces/downloads/nvidia-615.78.08
cp "$package"/firmware/*.bin "$root/lib/firmware/nvidia/615.78.08/"
cp "$package/libcuda.so.615.78.08" "$package/libnvidia-gpucomp.so.615.78.08" "$root/usr/lib/"
ln -sf libcuda.so.615.78.08 "$root/usr/lib/libcuda.so.1"
ln -sf libnvidia-gpucomp.so.615.78.08 "$root/usr/lib/libnvidia-gpucomp.so.1"
gcc -O2 -Wall -Wextra "$repo/experiments/gpu-kexec/warm-reference.c" -ldl -o "$root/reference"
cp /workspaces/build/gpu-serve/reference/smoke.cubin "$root/"
while read -r dep; do if [ -f "$dep" ]; then cp --parents "$dep" "$root"; fi; done < <(ldd "$root/reference" "$root/request-reference" /sbin/kexec "$package/libcuda.so.615.78.08" "$package/libnvidia-gpucomp.so.615.78.08" | grep -oE '/[^ ()]+' | sort -u)
gcc -O2 -shared -fPIC "$repo/experiments/gpu-kexec/state.c" -o "$root/state.so"
cp "$repo/experiments/gpu-kexec/warm-init.sh" "$root/init";chmod +x "$root/init"
(cd "$root"; find . -print0 | cpio --null -o -H newc 2>/dev/null | gzip -1) > "$output/warm-init.cpio.gz"
# Keep this experiment's immutable inputs separate from live L1 compiler output.
if [ ! -f "$base/disk-files/weights.bin" ]; then cp --reflink=auto /workspaces/models/qwen3-0.6b/qwen3-bf16.bin "$base/disk-files/weights.bin"; fi
if [ ! -f "$base/disk-files/qwen.cubin" ]; then cp "$base/offline-qwen/qwen.cubin" "$base/disk-files/qwen.cubin"; fi
if [ "$output" != "$base" ]; then
 for file in weights.bin qwen.cubin; do
  [ -f "$output/disk-files/$file" ] || ln "$base/disk-files/$file" "$output/disk-files/$file"
 done
fi
gcc -O3 "$repo/experiments/gpu-kexec/hash-file.c" -o "$base/hash-file"
python3 - <<'META'
from pathlib import Path
import json,hashlib,subprocess
base=Path('/workspaces/kexec');weights=base/'disk-files/weights.bin';cubin=base/'disk-files/qwen.cubin'
m={'weights_bytes':weights.stat().st_size,'cubin_bytes':cubin.stat().st_size,'cubin_offset':(weights.stat().st_size+0x1fffff)&~0x1fffff}
for name,p in [('weights',weights),('cubin',cubin)]:
 m[name+'_fnv']=int(subprocess.check_output([str(base/'hash-file'),str(p)],text=True));m[name+'_sha256']=hashlib.sha256(p.read_bytes()).hexdigest()
assert m['weights_sha256']=='15f274d4434191168c6f15fa249181aec8691cec378ae066e9e8843a9b171efb'
assert m['cubin_sha256']=='bcab0f48252e3bf3750ce6b078da8cf7c741622f078490265d56d9e772e3fef4'
(base/'payload-files.json').write_text(json.dumps(m,indent=2)+'\n')
META
cp "$base/build-gpu/arch/x86/boot/bzImage" "$output/disk-files/target"
truncate -s 2G "$output/payload.ext4"
mkfs.ext4 -q -F -d "$output/disk-files" "$output/payload.ext4"
sha256sum "$output/warm-init.cpio.gz" "$output/payload.ext4" "$output/disk-files/target" > "$output/GPU-SHA256SUMS"
