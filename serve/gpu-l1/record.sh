#!/usr/bin/env bash
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
exec flock $(mos_path gpu_lock) python3 "$repo/serve/gpu-l1/record.py" "$@"
