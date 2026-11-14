#!/usr/bin/env bash
# Reuse the pinned L1 builder; all source/output mutations stay in this lane.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
export MEGAKERNEL_L1_BUILD=${MEGAKERNEL_L1_BUILD:-/workspaces/megakernel/batch/paged-native}
export MEGAKERNEL_NATIVE_BUILD=/workspaces/megakernel/batch/native
python3 - "$repo" <<'PY'
from pathlib import Path
import os,subprocess
repo=Path(__import__('sys').argv[1]);s=(repo/'serve/megakernel/build-native.sh').read_text()
s=s.replace('out=$base/native','out=$MEGAKERNEL_NATIVE_BUILD')
s=s.replace('python3 "$repo/experiments/megakernel/patch-native.py"','python3 "$repo/experiments/megakernel/patch-native.py"\npython3 "$repo/experiments/megakernel/patch-batch-native.py"')
s=s.replace('git -C "$repo" show ea1679f:serve/gpu-l1/resource-trace.json > "$launch/resource-trace.json"','test -f "$launch/resource-trace.json"')
# Running via stdin needs the original repo binding rather than dirname "$0".
s=s.replace('repo=$(cd "$(dirname "$0")/../.." && pwd)','repo='+str(repo))
subprocess.run(['bash'],input=s,text=True,check=True)
PY
