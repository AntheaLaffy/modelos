#!/usr/bin/env bash
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
root=${1:?private production root}
bundle=${2:?qualified production bundle}
mkdir -p "$root"
if [ ! -d "$root/linux" ];then cp -a --reflink=auto /workspaces/kernels/linux "$root/linux";fi
if [ ! -d "$root/native" ];then
 cp -a --reflink=auto /workspaces/kernels/native "$root/native"
 rm -f "$root/native/Makefile" "$root/native/source"
fi
cp /workspaces/kernels/linux/init/modelos_l1/{launch,replay}.c "$root/linux/init/modelos_l1/"
# A new capture is qualified by run.py after binding; existing bundles retain
# their module-identity check. Both start from a fresh symbolic resource plan.
if [ -f "$bundle/schedule.json" ];then
 cp /workspaces/kernels/bundles/20261103T042109Z-native-compose/native/.config "$root/native/.config"
else
 cp "$bundle/native/.config" "$root/native/.config"
fi
python3 "$repo/serve/gpu-l1/image.py" header "$repo/serve/gpu-l1/workload-image.json" "$root/native/init/modelos_l1/l1-image.h"
python3 "$repo/serve/gpu-l1/trace.py" header "$repo/serve/gpu-l1/resource-trace.json" "$repo/serve/gpu-l1/workload-image.json" "$root/native/init/modelos_l1/l1-plan.h"
python3 "$repo/serve/core/production-install.py" "$root" "$bundle"
python3 "$repo/serve/gpu-l1/production/optimize.py" "$root"
# Serve's optimizer recognizes its compact-row output. Core's prefill returns
# fixed owner rows; read those through the same device-metadata accessor.
python3 - "$root" <<'PYCODE'
from pathlib import Path
import sys
p=Path(sys.argv[1])/'linux/init/modelos_l1/production-engine.h'
s=p.read_text().replace('READ_ONCE(*(NvU64 *)((char *)c->r->host.cpu+0xf00000+PRODUCTION_META_IDS+(phase?row:work[row].handle.slot)*8))', 'metadata_token(c,phase?row:work[row].handle.slot)')
p.write_text(s)
PYCODE
if [ "${3:-}" = launch-control ];then python3 "$repo/serve/core/launch-control.py" "$root";fi
src=$root/linux;out=$root/native;nv=/workspaces/src/nvidia-modelos
"$src/scripts/config" --file "$out/.config" -e MODELOS_SERVE -e MODELOS_L1_TCP
make -C "$src" O="$out" LLVM=1 olddefconfig
make -C "$src" O="$out" LLVM=1 -j4 prepare
flags=$(sh "$nv/kernel-open/conftest.sh" clang x86_64 "$src" "$out" build_cflags)
flags+=" -I$out/drivers/modelos-nvidia -I$nv/kernel-open"
make -C "$src" O="$out" LLVM=1 -j4 IGNORE_CC_MISMATCH=1 NV_CFLAGS_FROM_CONFTEST="$flags" bzImage vmlinux
