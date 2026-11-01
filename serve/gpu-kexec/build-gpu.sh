#!/usr/bin/env bash
# Compile only in this lane's trees. No install, host driver or GPU operations.
set -euo pipefail
export PYTHONHASHSEED=0
repo=$(cd "$(dirname "$0")/../.." && pwd)
base=/workspaces/kexec
src="$base/linux-modelos"; nv="$base/nvidia-modelos"; out="$base/build-gpu"
linux_pin=1761a80dcc7c9bbe21c6e4cb64bee241fb98ad95
diagnostics_pin=22ca1337e1cef84d4565df759d407dd4c268cdde
linux_tree=9e372985ca0cc0d7eb8f66a69aaadfc9f89ec27f
nv_pin=3751c47901dccc668830e38f8970c06788a4e314
checkout() {
 local dir=$1 remote=$2 pin=$3
 if [ ! -d "$dir/.git" ]; then
  mkdir -p "$dir"; git -C "$dir" init
  git -C "$dir" fetch --depth 1 "$remote" "$pin"
  git -C "$dir" checkout --detach FETCH_HEAD
 fi
 if [ "$dir" = "$src" ]; then
  # Pin the measured old workload plus the public observation-only commit.
  # New L1 concurrency/TCP changes on the shared branch are outside this ablation.
  if [ "$(git -C "$dir" write-tree)" != "$linux_tree" ]; then
   test "$(git -C "$dir" rev-parse HEAD)" = "$pin"
   git -C "$dir" diff --quiet HEAD --
   git -C "$dir" fetch --depth 2 "$remote" "$diagnostics_pin"
   git -C "$dir" cherry-pick --no-commit "$diagnostics_pin"
  fi
  test "$(git -C "$dir" write-tree)" = "$linux_tree"
  git -C "$dir" diff --quiet
 else
  test "$(git -C "$dir" rev-parse HEAD)" = "$pin"
  git -C "$dir" diff --quiet HEAD --
 fi
}
checkout "$src" https://github.com/yunwei37/linux.git "$linux_pin"
checkout "$nv" https://github.com/yunwei37/open-gpu-kernel-modules.git "$nv_pin"
if [ -e "$src/drivers/modelos-nvidia" ]; then
 test "$(readlink -f "$src/drivers/modelos-nvidia")" = "$nv/kernel-open"
else ln -s "$nv/kernel-open" "$src/drivers/modelos-nvidia"; fi
make -C "$nv" -j4 kernel-open/nvidia/nv-kernel.o_binary
# Freeze replay metadata and the offline arithmetic independently of live lanes.
inputs="$base/pinned-l1-inputs"
mkdir -p "$inputs"
git -C "$repo" archive 1f5df47c1b16c89f4f55799efc80861da7d4c821 serve/gpu-l1/image.py serve/gpu-l1/trace.py serve/gpu-l1/decode.py serve/gpu-l1/normalize.py serve/gpu-l1/resource-trace.json serve/gpu-l1/workload-image.json serve/gpu-l1/make-qwen.py serve/qwen.h serve/qwen_fp.c docs/minimal-serve/reference.json | tar -xf - -C "$inputs"

export PTXAS=${PTXAS:-/workspaces/venvs/gpu-serve/lib/python3.13/site-packages/nvidia/cuda_nvcc/bin/ptxas}
if [ ! -f "$base/offline-qwen/image.json" ]; then
 python3 "$inputs/serve/gpu-l1/make-qwen.py" --repo "$inputs" --out "$base/offline-qwen" --ptxas "$PTXAS"
fi
# Match the tested compile-time resources to the cubin actually handed over.
python3 - "$base/offline-qwen/image.json" <<'PY'
import json,sys
m=json.load(open(sys.argv[1]))
assert m['cubin_sha256']=='bcab0f48252e3bf3750ce6b078da8cf7c741622f078490265d56d9e772e3fef4'
assert (m['registers'],m['shared_bytes'],m['stack_bytes'])==(55,1028,0)
PY
mkdir -p "$out/init/modelos_l1" "$base/disk-files" "$base/firmware/nvidia/615.78.08"
for f in gsp_ga10x.bin ucodes_ga10x.bin gsp_tu10x.bin ucodes_tu10x.bin; do
 cp "/workspaces/downloads/nvidia-615.78.08/firmware/$f" "$base/firmware/nvidia/615.78.08/"
done
cp "$repo/serve/gpu-kexec/configs/gpu-receiver.config" "$out/.config"
"$src/scripts/config" --file "$out/.config" --set-str EXTRA_FIRMWARE_DIR "$base/firmware"
python3 "$inputs/serve/gpu-l1/image.py" header "$inputs/serve/gpu-l1/workload-image.json" "$out/init/modelos_l1/l1-image.h" --qwen "$base/offline-qwen/image.json"
python3 "$inputs/serve/gpu-l1/image.py" golden "$inputs/docs/minimal-serve/reference.json" "$out/init/modelos_l1/l1-golden.h"
python3 "$inputs/serve/gpu-l1/trace.py" header "$inputs/serve/gpu-l1/resource-trace.json" "$inputs/serve/gpu-l1/workload-image.json" "$out/init/modelos_l1/l1-plan.h"
if [ -n "${KEXEC_CONFIG_FRAGMENT:-}" ]; then
 "$src/scripts/kconfig/merge_config.sh" -m -O "$out" "$out/.config" "$KEXEC_CONFIG_FRAGMENT"
fi
make -C "$src" O="$out" LLVM=1 olddefconfig
make -C "$src" O="$out" LLVM=1 -j4 prepare
flags=$(sh "$nv/kernel-open/conftest.sh" clang x86_64 "$src" "$out" build_cflags)
flags+=" -I$out/drivers/modelos-nvidia -I$nv/kernel-open"
make -C "$src" O="$out" LLVM=1 -j4 NV_CFLAGS_FROM_CONFTEST="$flags" drivers/modelos-nvidia/
make -C "$src" O="$out" LLVM=1 -j4 NV_CFLAGS_FROM_CONFTEST="$flags" bzImage vmlinux
sha256sum "$out/arch/x86/boot/bzImage" "$out/vmlinux" > "$out/SHA256SUMS"
