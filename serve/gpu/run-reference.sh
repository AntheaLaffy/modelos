#!/usr/bin/env bash
# Share the one physical GPU with L2; release it when this experiment ends.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
exec flock /workspaces/gpu.lock python3 "$repo/serve/gpu/run-reference.py"
