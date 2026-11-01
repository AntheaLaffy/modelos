#!/bin/bash
# Rebuild public fixed-consumer ablations without editing another lane's tree.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
base=${L2_NATIVE_BASE:-/workspaces/l2/reproduce}
mkdir -p "$base"
exec 9>"$base/native.lock"; flock 9
case ${1:-nonames} in
 native0) pin=7beb63f49b443ef2c0c80af7d7b5c2bc48aa36b5;;
 nohistory) pin=a5a58010798456b7da015a923509c231398bf444;;
 nonames) pin=d8dca5d0dd0924b260074885e98d3fc1f242fc4b;;
 *) echo 'usage: build-native.sh native0|nohistory|nonames' >&2; exit 2;;
esac
src=$base/linux; nv=$base/nvidia; out=$base/build
kernel_pin=6a108415b0178979ecf77b337cbe02581a78d65b
inputs_pin=5d306454ca2906e3ff6b3b1b084e657180d541ab
if [ ! -d "$src/.git" ]; then git clone --depth 1 --branch modelos/l2-native-v6.18.57 https://github.com/yunwei37/linux.git "$src"; fi
if [ ! -d "$nv/.git" ]; then git clone --depth 16 --branch modelos/l2-native-615.78.08 https://github.com/yunwei37/open-gpu-kernel-modules.git "$nv"; fi
# Refuse to overwrite an experiment's tracked changes.
for tree in "$src" "$nv"; do git -C "$tree" diff --exit-code; git -C "$tree" diff --cached --exit-code; done
git -C "$src" checkout --detach "$kernel_pin"
git -C "$nv" checkout --detach "$pin"
mkdir -p "$base/inputs" "$out/init/modelos_l1"
for name in image.py decode.py normalize.py workload-image.json; do
 git -C "$repo" show "$inputs_pin:serve/gpu-l1/$name" > "$base/inputs/$name"
done
python3 "$base/inputs/image.py" header "$base/inputs/workload-image.json" "$out/init/modelos_l1/l1-image.h"
if [ -e "$src/drivers/modelos-nvidia" ] && [ ! -L "$src/drivers/modelos-nvidia" ]; then echo 'driver link path is occupied' >&2; exit 1; fi
ln -sfn "$nv/kernel-open" "$src/drivers/modelos-nvidia"
cp "$repo/serve/gpu-l2/native.config" "$out/.config"
make -C "$nv" -j4 kernel-open/nvidia/nv-kernel.o_binary
make -C "$src" O="$out" LLVM=1 olddefconfig
make -C "$src" O="$out" LLVM=1 -j4 prepare
flags=$(sh "$nv/kernel-open/conftest.sh" clang x86_64 "$src" "$out" build_cflags)
flags+=" -I$out/drivers/modelos-nvidia -I$nv/kernel-open"
make -C "$src" O="$out" LLVM=1 -j4 NV_CFLAGS_FROM_CONFTEST="$flags" drivers/modelos-nvidia/
make -C "$src" O="$out" LLVM=1 -j4 NV_CFLAGS_FROM_CONFTEST="$flags" bzImage vmlinux
python3 - "$out" "$kernel_pin" "$pin" "$inputs_pin" <<'END'
import json,sys,hashlib
from pathlib import Path
Path(sys.argv[1],'l2-build-inputs.json').write_text(json.dumps(dict(kernel=sys.argv[2],driver=sys.argv[3],workload=sys.argv[4],config_sha256=hashlib.sha256(Path(sys.argv[1],'.config').read_bytes()).hexdigest(),header_sha256=hashlib.sha256(Path(sys.argv[1],'init/modelos_l1/l1-image.h').read_bytes()).hexdigest()),indent=2)+'\n')
END
echo L2_NATIVE_READY
