#!/bin/bash
# Extract guest tools into lane-owned storage; do not alter host packages.
set -euo pipefail
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
source "$repo/tools/paths.sh"
base=$(mos_path hw)/tools
mkdir -p "$base/debs" "$base/root"
cd "$base/debs"
apt-cache depends --recurse --important --no-recommends --no-suggests fio > "$base/dependencies.txt"
python3 - "$base" <<'PY'
import sys
from pathlib import Path
p=Path(sys.argv[1]);lines=(p/'dependencies.txt').read_text().splitlines()
(p/'packages.txt').write_text('\n'.join(x for x in lines if x and not x[0].isspace() and not x.startswith('<'))+'\n')
PY
xargs -a "$base/packages.txt" apt-get download > "$base/download.log" 2>&1
for package in ./*.deb; do dpkg-deb -x "$package" "$base/root"; done
LD_LIBRARY_PATH="$base/root/usr/lib/x86_64-linux-gnu:$base/root/usr/lib/x86_64-linux-gnu/ceph" "$base/root/usr/bin/fio" --version
