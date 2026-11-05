#!/usr/bin/env bash
# One retained configuration, one locked stock-driver guest.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
name=$1
[[ "$name" =~ ^[a-zA-Z0-9-]+$ ]]
base=/workspaces/megakernel/optimization
test -f "$base/configs/$name.json"
cd "$repo"
python3 - "$name" <<'PY'
from pathlib import Path
import sys
name=sys.argv[1]
s=Path('/workspaces/megakernel/job-dps.sh').read_text()
s=s.replace('python serve/megakernel/qualify-dps.py',
 f'DPS_EXPERIMENT=/workspaces/megakernel/optimization/configs/{name}.json CUDA_CACHE_MAXSIZE=134217728 python serve/megakernel/optimize-dps.py')
Path(f'/workspaces/megakernel/optimization/job-{name}.sh').write_text(s)
PY
status=0
flock /workspaces/gpu.lock python3 serve/megakernel/stock-guest.py \
 --job "$base/job-$name.sh" > "$base/guest-$name.log" 2>&1 || status=$?
test "$(cat /sys/bus/pci/devices/0000:02:00.0/vendor)" = 0x10de
test ! -e /workspaces/logs/gpu-serve/GPU_NEEDS_HOST_REBOOT
python3 - "$name" <<'PY'
from pathlib import Path
import json,sys
p=Path('/workspaces/megakernel/optimization/results')/sys.argv[1]/'result.json'
if not p.exists():
 print('DPS_EXPERIMENT_NO_RESULT',sys.argv[1],flush=True)
 raise SystemExit(1)
d=json.loads(p.read_text())
print('DPS_RESULT',sys.argv[1],d['qualified'],d['eligible_rate'],d['runtime'],flush=True)
raise SystemExit(0 if d['qualified'] else 2)
PY
exit "$status"
