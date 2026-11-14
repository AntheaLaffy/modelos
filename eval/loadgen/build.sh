#!/usr/bin/env bash
# Compatibility during migration: the build implementation lives in one place.
set -euo pipefail
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
source "$repo/tools/paths.sh"
output=${1:-$(mos_path build)/serve/loadgen/loadgen}
python3 - "$repo" "$output" <<'PY'
from pathlib import Path
import shutil
import sys
sys.path.insert(0, sys.argv[1])
from tools.host_client import build
output = Path(sys.argv[2]).resolve()
build(output.parent)
if output.name != "loadgen":
    shutil.copyfile(output.parent / "loadgen", output)
PY
