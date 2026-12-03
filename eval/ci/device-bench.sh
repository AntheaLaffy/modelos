#!/bin/bash
# One hourly portion of the frozen real-traffic suite; raw receipts stay on disk.
set -u
REPO=$(cd "$(dirname "$0")/../.." && pwd)
COORD=${COORD:-/workspaces/.agent-state/coordinator}
BUILD=${MODELOS_BUILD:-/workspaces/core/mtp-build}
OUT=${OUT:-$REPO/results/bench}
commit=$(git -C "$REPO" rev-parse HEAD)
stamp=$(date -u +%Y%m%dT%H%M%SZ)
work=${MODELOS_EVIDENCE:-/workspaces/modelos/evidence}/ci-device/${GITHUB_RUN_ID:-$stamp}-${GITHUB_RUN_ATTEMPT:-1}-${RUNNER_NAME:-local}
mkdir -p "$OUT" "$work"
if [ -n "${GITHUB_OUTPUT:-}" ]; then echo "receipt=$work" >> "$GITHUB_OUTPUT"; fi
touch "$COORD/device-quiet"
trap 'mv "$COORD/device-quiet" "$COORD/device-quiet.off" 2>/dev/null || true' EXIT
python3 "$REPO/eval/bench/suite.py" --prepare-inputs --part "${1:?suite part required}" --out "$work/suite" --build "$BUILD" > "$work/suite.log" 2>&1
rc=$?
result="$OUT/${stamp}-${commit:0:9}-${RUNNER_NAME:-local}.json"
if [ -f "$work/suite/suite.json" ]; then
  cp "$work/suite/suite.json" "$result"
  if [ -n "${GITHUB_OUTPUT:-}" ]; then echo "result=$result" >> "$GITHUB_OUTPUT"; fi
fi
exit "$rc"
