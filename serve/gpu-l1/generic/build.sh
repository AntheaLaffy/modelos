#!/usr/bin/env bash
set -euo pipefail
export TMPDIR=${MODELOS_SERVE_TMP:-/workspaces/serve/tmp}
export CARGO_HOME=${CARGO_HOME:-/workspaces/serve/cargo-home}
mkdir -p "$TMPDIR" "$CARGO_HOME"
if [ -d /workspaces/serve/toolchain/usr/bin ];then
 export PATH=/workspaces/serve/toolchain/usr/bin:$PATH
fi
if ! command -v clang >/dev/null && [ -x /workspaces/serve/toolchain/usr/lib/llvm-19/bin/clang ];then
 export PATH=/workspaces/serve/toolchain/usr/lib/llvm-19/bin:$PATH
 export LD_LIBRARY_PATH=/workspaces/serve/toolchain/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
fi
if [ -f /workspaces/serve/toolchain/usr/include/gelf.h ];then
 export C_INCLUDE_PATH=/workspaces/serve/toolchain/usr/include:/workspaces/serve/toolchain/usr/include/x86_64-linux-gnu${C_INCLUDE_PATH:+:$C_INCLUDE_PATH}
 export LIBRARY_PATH=/workspaces/serve/toolchain/usr/lib/x86_64-linux-gnu${LIBRARY_PATH:+:$LIBRARY_PATH}
 export PKG_CONFIG_PATH=/workspaces/serve/toolchain/usr/lib/x86_64-linux-gnu/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}
fi
repo=$(cd "$(dirname "$0")/../../.." && pwd)
root=$1;capture=$2
mkdir -p "$root"
cache=${3:-/workspaces/serve/generic-build-cache}
mkdir -p "$cache"
exec 200>"$cache/build.lock"
flock 200
if [ ! -e "$root/linux" ] && [ ! -e "$root/native" ];then
 mkdir -p "$cache"
 ln -s "$cache/linux" "$root/linux"
 ln -s "$cache/native" "$root/native"
fi
if [ ! -d "$root/linux" ];then
 cp -al /workspaces/kernels/linux "$(readlink -m "$root/linux")"
 python3 - "$root/linux/init" <<'PY'
from pathlib import Path
import os,shutil,sys
for p in Path(sys.argv[1]).rglob('*'):
 if p.is_file()and not p.is_symlink():
  q=p.with_name(p.name+'.generic-detach');shutil.copy2(p,q);os.replace(q,p)
PY
fi
if [ ! -d "$root/native" ];then
 cp -a --reflink=auto /workspaces/kernels/native "$(readlink -m "$root/native")"
 rm -f "$root/native/Makefile" "$root/native/source"
fi
/workspaces/venvs/perf-sglang/bin/python "$repo/serve/gpu-l1/generic/compile.py" "$capture" "$root"
python3 "$repo/serve/gpu-l1/image.py" header "$repo/serve/gpu-l1/workload-image.json" "$root/native/init/modelos_l1/l1-image.h"
python3 "$repo/serve/gpu-l1/trace.py" header "$repo/serve/gpu-l1/resource-trace.json" "$repo/serve/gpu-l1/workload-image.json" "$root/native/init/modelos_l1/l1-plan.h"
python3 "$repo/serve/gpu-l1/generic/install.py" "$root"
python3 "$repo/serve/gpu-l1/generic/account-net.py" "$root/linux"
"$root/linux/scripts/config" --file "$root/native/.config" -d MODELOS_L1_QWEN -d MODELOS_L1_LAUNCH -e MODELOS_L1_TCP -e MODELOS_SERVE -e MTRR -e X86_PAT
cargo clean --manifest-path "$root/linux/init/modelos_serve/core/freestanding/Cargo.toml" --target-dir "$root/native/init/modelos_serve/core-target" --target x86_64-unknown-none --release -p modelos-kernel-core
src=$(readlink -f "$root/linux");out=$(readlink -f "$root/native");nv=/workspaces/src/nvidia-modelos
make -C "$src" O="$out" LLVM=1 olddefconfig
make -C "$src" O="$out" LLVM=1 -j4 prepare
flags=$(sh "$nv/kernel-open/conftest.sh" clang x86_64 "$src" "$out" build_cflags)
flags+=" -I$out/drivers/modelos-nvidia -I$nv/kernel-open"
make -C "$src" O="$out" LLVM=1 -j4 IGNORE_CC_MISMATCH=1 NV_CFLAGS_FROM_CONFTEST="$flags" bzImage vmlinux
cp "$out/arch/x86/boot/bzImage" "$root/bzImage"
