#!/usr/bin/env bash
# Historical composed-provider control. The service uses modelos image build --serve.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../../.." && pwd)
root=${1:-/workspaces/serve/production}
bundle=${2:-/workspaces/kernels/bundles/20261103T042109Z-native-compose}
mode=${3:-cohort}
case "$mode" in cohort|continuous) ;; *) echo "expected cohort or continuous" >&2; exit 2;; esac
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
shared=$(python3 - "$bundle" <<'PYSHARED'
import json,sys
from pathlib import Path
p=Path(sys.argv[1]);p=p if (p/'schedule.json').exists() else Path(json.loads((p/'binding.json').read_text())['snapshot'])
print(int(json.loads((p/'schedule.json').read_text()).get('shared_kv',False)))
PYSHARED
)
if [ "$mode" = continuous ] && [ "$shared" = 0 ];then
 python3 "$repo/serve/core/production-install.py" "$root" "$bundle"
 python3 - "$root" <<'PYCONT'
import json,sys
from pathlib import Path
p=Path(sys.argv[1])/'binding.json';b=json.loads(p.read_text());b['admission']='continuous';p.write_text(json.dumps(b,indent=2)+'\n')
if b['batch_size']==1:
 import re
 eligible=[int(m[1])for name in b['frames']if (m:=re.fullmatch(r'prefill_(\d+)_p3',name))]
 maximum=max(eligible,default=3)
 p=Path(sys.argv[1])/'linux/init/modelos_serve/core_transport.c'
 s=p.read_text().replace(',3,127,0,0)',',3,%d,0,0)'%maximum);p.write_text(s)
PYCONT
else
 python3 "$repo/serve/gpu-l1/production/install.py" "$root" "$bundle"
fi
python3 "$repo/serve/gpu-l1/production/optimize.py" "$root"
# Copied Cargo dep-info can retain the previous tree's absolute source paths.
# Retain build-std, but invalidate this small crate before binding a new Image.
cargo clean --manifest-path "$root/linux/init/modelos_serve/core/freestanding/Cargo.toml" \
 --target-dir "$root/native/init/modelos_serve/core-target" --target x86_64-unknown-none \
 --release -p modelos-kernel-core
src=$root/linux;out=$root/native;nv=/workspaces/src/nvidia-modelos
"$src/scripts/config" --file "$out/.config" -e MODELOS_SERVE -e MODELOS_L1_TCP
make -C "$src" O="$out" LLVM=1 olddefconfig
make -C "$src" O="$out" LLVM=1 -j4 prepare
flags=$(sh "$nv/kernel-open/conftest.sh" clang x86_64 "$src" "$out" build_cflags)
flags+=" -I$out/drivers/modelos-nvidia -I$nv/kernel-open"
make -C "$src" O="$out" LLVM=1 -j4 IGNORE_CC_MISMATCH=1 NV_CFLAGS_FROM_CONFTEST="$flags" bzImage vmlinux
