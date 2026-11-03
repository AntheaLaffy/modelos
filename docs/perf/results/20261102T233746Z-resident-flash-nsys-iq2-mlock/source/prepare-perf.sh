#!/usr/bin/env bash
# Extract Debian's native profiler and dependencies on root NVMe, without apt install.
set -euo pipefail
base=/tmp/modelos-perf
mkdir -p "$base/perf-debs" "$base/perf-root"
cd "$base/perf-debs"
apt-cache depends --recurse --important --no-recommends --no-suggests linux-perf > dependencies.txt
python3 - <<'PY' > packages.txt
from pathlib import Path
for line in Path('dependencies.txt').read_text().splitlines():
 if line and not line[0].isspace() and not line.startswith('<'):print(line)
PY
xargs -a packages.txt apt-get download > download.log 2>&1
for p in ./*.deb; do dpkg-deb -x "$p" "$base/perf-root"; done
sha256sum ./*.deb > sha256.txt
LD_LIBRARY_PATH="$base/perf-root/usr/lib/x86_64-linux-gnu" "$base/perf-root/usr/bin/perf" --version
