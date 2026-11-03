#!/usr/bin/env bash
# CPU-only package extraction, without modifying the Workspace package database.
set -euo pipefail
base=/tmp/modelos-perf
mkdir -p "$base/fio-debs" "$base/fio-root"
cd "$base/fio-debs"
apt-cache depends --recurse --important --no-recommends --no-suggests fio > dependencies.txt
python3 - <<'PY' > packages.txt
from pathlib import Path
for line in Path('dependencies.txt').read_text().splitlines():
 if line and not line[0].isspace() and not line.startswith('<'):print(line)
PY
xargs -a packages.txt apt-get download > download.log 2>&1
for p in ./*.deb;do dpkg-deb -x "$p" "$base/fio-root";done
sha256sum ./*.deb > sha256.txt
LD_LIBRARY_PATH="$base/fio-root/usr/lib/x86_64-linux-gnu:$base/fio-root/usr/lib/x86_64-linux-gnu/ceph" "$base/fio-root/usr/bin/fio" --version
