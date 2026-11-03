#!/usr/bin/env bash
# Preparation uses CPU/network only; never loads a host GPU driver.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
base=/workspaces/build/perf
mkdir -p "$base" /workspaces/venvs
if [ ! -x /workspaces/venvs/perf-tools/bin/uv ]; then
 python3 -m venv /workspaces/venvs/perf-tools
 /workspaces/venvs/perf-tools/bin/pip install uv
fi
export UV_PYTHON_INSTALL_DIR="$base/python" UV_CACHE_DIR="$base/uv-cache" UV_LOCK_TIMEOUT=1800
uv=/workspaces/venvs/perf-tools/bin/uv
"$uv" python install 3.12.16
backend=${1:?Usage: prepare.sh vllm|sglang|trtllm|guest|cuda|mpi|megakernel|ncu}
if [ "$backend" = nsys ]; then
 target=/tmp/modelos-perf/nsys
 mkdir -p "$target"
 curl -fL https://developer.download.nvidia.com/compute/cuda/repos/debian12/x86_64/nsight-systems-2026.3.2_2026.3.2.476-1_amd64.deb -o /tmp/modelos-perf/nsys.deb
 echo 'e9bf0ff9c613ff5545095a4177676a9579cb666e78c8621c3792f3559e2c1690  /tmp/modelos-perf/nsys.deb' | sha256sum -c -
 dpkg-deb -x /tmp/modelos-perf/nsys.deb "$target"
 exit
fi
if [ "$backend" = ncu ]; then
 curl -fL https://developer.download.nvidia.com/compute/cuda/repos/debian12/x86_64/nsight-compute-2026.3.1_2026.3.1.2-1_amd64.deb -o "$base/ncu.deb"
 echo "0d8beea4a30c4410d59f5ad2b36457506034d99f9ff04cca481acef92bad7069  $base/ncu.deb" | sha256sum -c -
 dpkg-deb -x "$base/ncu.deb" "$base/ncu"
 exit
fi
if [ "$backend" = cuda ]; then
 "$uv" pip install --python /workspaces/venvs/perf-vllm/bin/python --target "$base/cuda" nvidia-cuda-nvcc==13.0.88 nvidia-cuda-crt==13.0.88 nvidia-cuda-runtime==13.0.96 nvidia-cuda-cccl==13.0.85 nvidia-nvvm==13.0.88 nvidia-curand==10.4.0.35 nvidia-cublas==13.0.0.19
 for name in cudart cublas cublasLt; do ln -sf lib$name.so.13 "$base/cuda/nvidia/cu13/lib/lib$name.so"; done
 ln -sfn lib "$base/cuda/nvidia/cu13/lib64"
 exit
fi
if [ "$backend" = megakernel ]; then
 source=/workspaces/src/perf-qwen-megakernel
 if [ ! -d "$source" ]; then
  git clone --no-checkout https://github.com/AlpinDale/qwen_megakernel "$source"
  git -C "$source" checkout --detach 5030e154d39ecd054df03eb4dd9c8aa8185414d1
 fi
 test "$(git -C "$source" rev-parse HEAD)" = 5030e154d39ecd054df03eb4dd9c8aa8185414d1
 exit
fi
if [ "$backend" = mpi ]; then
 mkdir -p "$base/mpi-debs" "$base/mpi"
 cd "$base/mpi-debs"
 apt-get download libopenmpi40 libpmix2t64 libhwloc15 libevent-core-2.1-7t64 libevent-pthreads-2.1-7t64 libfabric1 libibverbs1 libucx0 libmunge2 libnl-3-200 libnl-route-3-200 libpsm2-2 libhwloc-plugins ibverbs-providers openmpi-bin openmpi-common
 for deb in *.deb; do dpkg-deb -x "$deb" "$base/mpi"; done
 sha256sum ./*.deb > "$base/mpi-packages.sha256"
 exit
fi
if [ "$backend" != guest ]; then
 venv=/workspaces/venvs/perf-$backend
 [ -x "$venv/bin/python" ] || "$uv" venv --python 3.12.16 "$venv"
 case "$backend" in
 vllm) "$uv" pip install --python "$venv/bin/python" vllm==0.32.0 aiohttp psutil accelerate;;
 sglang) "$uv" pip install --python "$venv/bin/python" 'sglang[all]==0.5.23' aiohttp psutil;;
 trtllm)
  "$uv" pip install --python "$venv/bin/python" torch==2.9.1 torchvision==0.24.1 torchaudio==2.9.1 --index-url https://download.pytorch.org/whl/cu130
  "$uv" pip install --python "$venv/bin/python" tensorrt_llm==1.2.1 --extra-index-url https://pypi.nvidia.com aiohttp psutil pyarrow==19.0.1;;
 *) echo "Unknown backend: $backend" >&2; exit 2;;
 esac
 "$uv" pip freeze --python "$venv/bin/python" > "$base/$backend-freeze.txt"
 exit
fi
# Reuse the qualified stock kernel/modules/firmware, without modifying them.
ref=/workspaces/build/gpu-serve/reference/root
test -f "$ref/nvidia.ko"
root="$base/root"
mkdir -p "$root"
if [ ! -f "$root/.prepared" ]; then
 cp -a --reflink=auto /usr "$root/"
 for name in bin sbin lib lib64; do cp -a /"$name" "$root/"; done
 mkdir -p "$root"/{etc/ssl,proc,sys,dev,run,tmp,workspaces}
 for name in passwd group nsswitch.conf ld.so.cache ld.so.conf os-release services protocols; do
  cp -L /etc/"$name" "$root/etc/" 2>/dev/null || true
 done
 cp -a /etc/ssl/certs "$root/etc/ssl/"
 cp /workspaces/downloads/nvidia-615.78.08/libnvidia-ml.so.615.78.08 "$root/usr/lib/"
 ln -sf libnvidia-ml.so.615.78.08 "$root/usr/lib/libnvidia-ml.so.1"
 cp /workspaces/downloads/nvidia-615.78.08/libcuda.so.615.78.08 /workspaces/downloads/nvidia-615.78.08/libnvidia-gpucomp.so.615.78.08 "$root/usr/lib/"
 ln -sf libcuda.so.615.78.08 "$root/usr/lib/libcuda.so.1"
 ln -sf libnvidia-gpucomp.so.615.78.08 "$root/usr/lib/libnvidia-gpucomp.so.1"
 cp /workspaces/downloads/nvidia-615.78.08/nvidia-smi "$root/usr/bin/"
 touch "$root/.prepared"
fi
mkdir -p "$root/etc/alternatives"
cp -a /etc/alternatives/. "$root/etc/alternatives/"
if [ -d "$base/mpi/usr" ]; then
 cp -a "$base/mpi/usr/." "$root/usr/"
 [ ! -d "$base/mpi/etc" ] || cp -a "$base/mpi/etc/." "$root/etc/"
 ldconfig -r "$root"
fi
ln -sf libcuda.so.615.78.08 "$root/usr/lib/libcuda.so"
mkdir -p "$root/usr/lib/firmware/nvidia/615.78.08"
cp "$ref"/lib/firmware/nvidia/615.78.08/*.bin "$root/usr/lib/firmware/nvidia/615.78.08/"
for name in ptxjitcompiler nvvm; do
 for lib in /workspaces/downloads/nvidia-615.78.08/libnvidia-$name.so.*; do
  [ -f "$lib" ] || continue
  cp "$lib" "$root/usr/lib/"
  soname=$(readelf -d "$lib" | sed -n 's/.*SONAME.*\[\(.*\)\]/\1/p')
  ln -sf "$(basename "$lib")" "$root/usr/lib/$soname"
 done
done
if [ -d /workspaces/venvs/perf-trtllm ]; then
 # MPI-spawned interpreters need native libraries in the image's loader search
 # path. Keep this engine's library links out of the other baseline root.
 trtroot="$base/root-trtllm"
 [ -d "$trtroot" ] || cp -al "$root" "$trtroot"
 site=/workspaces/venvs/perf-trtllm/lib/python3.12/site-packages
 for dir in "$site"/nvidia/cu13/lib "$site"/nvidia/nccl/lib "$site"/nvidia/nvshmem/lib "$site"/torch/lib "$site"/tensorrt_libs "$site"/tensorrt_llm/libs; do
  for lib in "$dir"/*.so*; do
   [ -f "$lib" ] || continue
   ln -sfn "$lib" "$trtroot/usr/lib/x86_64-linux-gnu/$(basename "$lib")"
  done
 done
fi
init="$base/init-root"
mkdir -p "$init"
cp -a "$ref/." "$init/"
for app in mkdir chroot modprobe ip; do ln -sf busybox "$init/bin/$app"; done
for module in 9p 9pnet_virtio; do
 while read -r action path rest; do
  [ "$action" = insmod ] || continue
  xz -dc "$path" > "$init/$(basename "$path" .xz)"
 done < <(modprobe --show-depends -S 6.12.113+deb13-amd64 "$module")
done
cp "$repo/serve/perf/init.sh" "$init/init"
chmod +x "$init/init"
mkdir -p "$init"/{sysroot,workspaces}
(cd "$init" && find . -print0 | cpio --null -o -H newc 2>/dev/null | gzip -1) > "$base/init.cpio.gz"
sha256sum /boot/vmlinuz-6.12.113+deb13-amd64 "$init/nvidia.ko" "$init/nvidia-uvm.ko" "$base/init.cpio.gz" > "$base/image-sha256.txt"
echo PERF_GUEST_PREPARED
