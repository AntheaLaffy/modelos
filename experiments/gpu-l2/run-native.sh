#!/bin/bash
set -euo pipefail
base=${L2_NATIVE_BASE:-/workspaces/l2/reproduce}
repo=$(cd "$(dirname "$0")/../.." && pwd)
mkdir -p "$base"
exec 9>"$base/native.lock"; flock 9
export L2_NATIVE_BASE=$base L1_RUN_TAG=${1:?unique run tag required}
exec flock /workspaces/gpu.lock python3 "$repo/experiments/gpu-l2/run-native.py"
