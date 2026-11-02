#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
base=/workspaces/kernels
mkdir -p "$base/init-root"
# Private init tree/job avoids modifying the perf and megakernel lanes.
cp -a /workspaces/build/perf/init-root/. "$base/init-root/"
sed 's@/workspaces/build/perf/job.sh@/workspaces/kernels/job.sh@' serve/perf/init.sh > "$base/init-root/init"
chmod +x "$base/init-root/init"
(cd "$base/init-root"; find . -print0 | cpio --null -o -H newc 2>/dev/null | gzip -n -1 > "$base/init.cpio.gz")
cuda=/workspaces/venvs/perf-sglang/lib/python3.12/site-packages/nvidia/cu13
gcc -shared -fPIC -O2 -Wall -Wextra -fmax-errors=4 -I"$cuda/include" serve/kernels/capture.c \
 -L"$cuda/lib" -Wl,-rpath,"$cuda/lib" -l:libcupti.so.13 -ldl -lpthread -o "$base/capture.so"
python3 -m py_compile serve/kernels/guest.py serve/kernels/experiment.py serve/kernels/sitecustomize.py
