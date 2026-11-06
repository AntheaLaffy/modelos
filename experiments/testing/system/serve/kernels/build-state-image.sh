#!/usr/bin/env bash
# Reuse L1's native RM bootstrap, with an opaque memory-image consumer.
set -euo pipefail
cd "$(dirname "$0")/../.."
root=${1:-/workspaces/kernels/state-image}
src=$root/linux
out=$root/native
nv=/workspaces/src/nvidia-modelos
mkdir -p "$root"
if [ ! -d "$src" ]; then cp -al /workspaces/kernels/linux "$src"; fi
if [ ! -d "$out" ]; then
 cp -a --reflink=auto /workspaces/kernels/native "$out"
 rm -f "$out/Makefile" "$out/source"
fi
python3 serve/gpu-l1/image.py header serve/gpu-l1/workload-image.json "$out/init/modelos_l1/l1-image.h"
python3 serve/gpu-l1/trace.py header serve/gpu-l1/resource-trace.json serve/gpu-l1/workload-image.json "$out/init/modelos_l1/l1-plan.h"
cp serve/kernels/image-restore.h "$root/state-data.h" "$out/init/modelos_l1/"
STATE_IMAGE_ROOT="$root" python3 - <<'PY'
from pathlib import Path
root=Path(__import__('os').environ['STATE_IMAGE_ROOT'])/'linux/init/modelos_l1'
# Always overlay the accepted source, never repeatedly patch the overlay.
source=Path('/workspaces/kernels/linux/init/modelos_l1/replay.c').read_text()
anchor='NV_STATUS modelos_l1_resources(nvidia_stack_t *stack'
assert anchor in source
source=source.replace(anchor,'#include "image-restore.h"\n'+anchor)
anchor=' L1_TRY("resource-trace",l1_replay(&c,NULL));'
assert source.count(anchor)==1
source=source.replace(anchor,anchor+'\n return state_image_restore(&c);')
# Keep only the address-space bootstrap; old workload buffers/channels are unrelated.
anchor='if(op->out==L1_VIRT)c->virt=r->value;'
assert source.count(anchor)==1
source=source.replace(anchor,'if(op->out==L1_VIRT){c->virt=r->value;return NV_OK;}')
temporary=root/'replay.state.c';temporary.write_text(source);temporary.replace(root/'replay.c')
PY
"$src/scripts/config" --file "$out/.config" -e MTRR -e X86_PAT
make -C "$src" O="$out" LLVM=1 olddefconfig
make -C "$src" O="$out" LLVM=1 -j4 prepare
probe_flags=$(sh "$nv/kernel-open/conftest.sh" clang x86_64 "$src" "$out" build_cflags)
probe_flags+=" -I$out/drivers/modelos-nvidia -I$nv/kernel-open"
make -C "$src" O="$out" LLVM=1 -j4 IGNORE_CC_MISMATCH=1 NV_CFLAGS_FROM_CONFTEST="$probe_flags" bzImage vmlinux
python3 kernel/audit-entry.py "$out/vmlinux" > "$root/entry-audit.json"
