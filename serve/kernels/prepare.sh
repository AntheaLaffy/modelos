#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source tools/paths.sh
base=$(mos_path kernels)
build=$(mos_path build)
venvs=$(mos_path venvs)
sources=$(mos_path sources)
mkdir -p "$base/init-root"
# Private init tree/job avoids modifying the perf and megakernel lanes.
cp -a "$build/perf/init-root/." "$base/init-root/"
sed "s@$build/perf/job.sh@$base/job.sh@" eval/workers/init.sh > "$base/init-root/init"
chmod +x "$base/init-root/init"
(cd "$base/init-root"; find . -print0 | cpio --null -o -H newc 2>/dev/null | gzip -n -1 > "$base/init.cpio.gz")
cuda="$venvs/perf-sglang/lib/python3.12/site-packages/nvidia/cu13"
gcc -shared -fPIC -O2 -Wall -Wextra -fmax-errors=4 -I"$cuda/include" serve/kernels/capture.c \
 -L"$cuda/lib" -Wl,-rpath,"$cuda/lib" -l:libcupti.so.13 -lpthread -o "$base/capture.so"
python3 -m py_compile serve/kernels/guest.py serve/kernels/experiment.py serve/kernels/sitecustomize.py
# Builder-only driver recorder for the unchanged-cubin stock control.
python3 - <<'PY'
from pathlib import Path
import re
nv=Path('$sources/nvidia-stock');out=Path('$base')
text='\n'.join((nv/'kernel-open/nvidia-uvm'/x).read_text() for x in ('uvm_ioctl.h','uvm_linux_ioctl.h'))
names=re.findall(r'^#define\s+(UVM_[A-Z0-9_]+)\s+(?:UVM_IOCTL_BASE\(|0x[0-9a-fA-F]+)',text,re.M)
a=['static size_t uvm_size(unsigned long request) {']
for name in names:
 if re.search(r'\b'+name+'_PARAMS'+r'\b',text):a+=['#ifdef '+name,'if(request=='+name+') return sizeof('+name+'_PARAMS);','#endif']
(out/'uvm-sizes.h').write_text('\n'.join(a+['return 0;','}'])+'\n')
PY
python3 serve/gpu-l1/alloc-schemas.py "$sources/nvidia-stock" "$base/alloc-sizes.h"
nv="$sources/nvidia-stock"
gcc -shared -fPIC -O2 -Wall -Wextra -pthread serve/gpu-l1/recorder.c -ldl \
 -I"$base" -I"$nv/src/common/sdk/nvidia/inc" -I"$nv/kernel-open/common/inc" \
 -I"$nv/kernel-open/nvidia-uvm" -I"$nv/src/nvidia/arch/nvalloc/unix/include" -o "$base/recorder.so"
