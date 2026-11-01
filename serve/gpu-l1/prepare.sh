#!/usr/bin/env bash
# Build the reference-only recorder and persistent workload outside Git.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
build=/workspaces/build/gpu-serve/l1
nv=/workspaces/src/nvidia-stock
mkdir -p "$build"
python3 - "$nv" "$build" <<'PY'
from pathlib import Path
import re,sys
text='\n'.join((Path(sys.argv[1])/'kernel-open/nvidia-uvm'/name).read_text()
               for name in ('uvm_ioctl.h','uvm_linux_ioctl.h'))
names=re.findall(r'^#define\s+(UVM_[A-Z0-9_]+)\s+(?:UVM_IOCTL_BASE\(|0x[0-9a-fA-F]+)',text,re.M)
lines=['static size_t uvm_size(unsigned long request) {']
for name in names:
    if re.search(r'\b'+name+'_PARAMS'+r'\b',text):
        lines += [f'#ifdef {name}',f'if(request=={name}) return sizeof({name}_PARAMS);','#endif']
lines += ['return 0;','}']
(Path(sys.argv[2])/'uvm-sizes.h').write_text('\n'.join(lines)+'\n')
PY
python3 "$repo/serve/gpu-l1/alloc-schemas.py" "$nv" "$build/alloc-sizes.h"
gcc -shared -fPIC -O2 -Wall -Wextra -pthread "$repo/serve/gpu-l1/recorder.c" -ldl \
 -I"$build" -I"$nv/src/common/sdk/nvidia/inc" -I"$nv/kernel-open/common/inc" \
 -I"$nv/kernel-open/nvidia-uvm" -I"$nv/src/nvidia/arch/nvalloc/unix/include" \
 -o "$build/recorder.so"
gcc -O2 -Wall -Wextra "$repo/serve/gpu-l1/persistent-reference.c" -ldl -o "$build/persistent-reference"
ptxas=$(find /workspaces/venvs/gpu-serve -type f -path '*/bin/ptxas' | head -1)
"$ptxas" -arch=sm_120 "$repo/serve/gpu-l1/persistent.ptx" -o "$build/persistent.cubin"
if [ ! -d "$build/root" ]; then cp -a /workspaces/build/gpu-serve/reference/root "$build/root"; fi
cp "$build/recorder.so" "$build/persistent-reference" "$build/persistent.cubin" "$build/root/"
cp "$repo/serve/gpu-l1/init.sh" "$build/root/init"
chmod +x "$build/root/init"
(cd "$build/root" && find . -print0 | cpio --null -o -H newc 2>/dev/null | gzip -1) > "$build/init.cpio.gz"
sha256sum "$build/recorder.so" "$build/persistent-reference" "$build/persistent.cubin" "$build/init.cpio.gz" > "$build/SHA256SUMS"
echo L1_REFERENCE_READY
