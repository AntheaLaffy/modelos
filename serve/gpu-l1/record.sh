#!/usr/bin/env bash
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
exec flock /workspaces/gpu.lock python3 "$repo/serve/gpu-l1/record.py" "$@"
