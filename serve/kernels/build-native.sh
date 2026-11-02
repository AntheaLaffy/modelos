#!/usr/bin/env bash
# Build the native loader fixture; no GPU access and no shared source edits.
set -euo pipefail
cd "$(dirname "$0")/../.."
src=/workspaces/kernels/linux
out=/workspaces/kernels/native
nv=/workspaces/src/nvidia-modelos
python3 - <<'PY'
from pathlib import Path
import os,shutil
source=Path('/workspaces/src/linux-serve');destination=Path('/workspaces/kernels/linux')
if not destination.exists():
 shutil.copytree(source,destination,symlinks=True,copy_function=os.link,ignore=shutil.ignore_patterns('.git'))
out=Path('/workspaces/kernels/native');(out/'init/modelos_l1').mkdir(parents=True,exist_ok=True)
if not (out/'.config').exists():
 shutil.copyfile('/workspaces/build/gpu-serve/kept-modelos-l1-efi.config',out/'.config')
PY
"$src/scripts/config" --file "$out/.config" --enable MODELOS_L1_LAUNCH \
 --disable MODELOS_L1_QWEN --disable MODELOS_L1_TCP --disable MODELOS_SERVE \
 --set-str EXTRA_FIRMWARE_DIR /workspaces/kernels/init-root/lib/firmware
python3 serve/gpu-l1/image.py header serve/gpu-l1/workload-image.json "$out/init/modelos_l1/l1-image.h"
python3 serve/gpu-l1/trace.py header serve/gpu-l1/resource-trace.json serve/gpu-l1/workload-image.json "$out/init/modelos_l1/l1-plan.h"
python3 serve/kernels/bind-native.py
make -C "$src" O="$out" LLVM=1 olddefconfig
make -C "$src" O="$out" LLVM=1 -j4 prepare
probe_flags=$(sh "$nv/kernel-open/conftest.sh" clang x86_64 "$src" "$out" build_cflags)
probe_flags+=" -I$out/drivers/modelos-nvidia -I$nv/kernel-open"
python3 - <<'COMPILERPY'
from pathlib import Path
import re,subprocess
text=Path('/workspaces/kernels/native/include/generated/compile.h').read_text()
kernel=re.search(r'clang version (\d+\.\d+\.\d+)',text)[1]
actual=subprocess.check_output(['clang','-dumpversion'],text=True).strip()
assert kernel==actual,(kernel,actual)
print('KERNEL_COMPILER_MATCH',kernel)
COMPILERPY
make -C "$src" O="$out" LLVM=1 -j4 IGNORE_CC_MISMATCH=1 NV_CFLAGS_FROM_CONFTEST="$probe_flags" drivers/modelos-nvidia/
make -C "$src" O="$out" LLVM=1 -j4 IGNORE_CC_MISMATCH=1 NV_CFLAGS_FROM_CONFTEST="$probe_flags" bzImage vmlinux
python3 kernel/audit-entry.py "$out/vmlinux" > /workspaces/kernels/native-entry-audit.json
cp /workspaces/kernels/launch.c.patch serve/kernels/native-launch.patch
cp /workspaces/kernels/replay.c.patch serve/kernels/native-memory.patch
cp /workspaces/kernels/plan.patch serve/kernels/native-plan.patch
