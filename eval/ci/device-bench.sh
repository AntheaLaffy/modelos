#!/bin/bash
# Device benchmark for either self-hosted GPU, beside normal development.
# Usage: eval/ci/device-bench.sh "<scene[:seconds]> ..."   (seconds default to 600)
# REPLAY=<existing receipt directory> reads the saved logs/status without running a scene.
# Job data and logs remain under /workspaces/modelos; only the summary is committed.
set -u
REPO=$(cd "$(dirname "$0")/../.." && pwd)
COORD=${COORD:-/workspaces/.agent-state/coordinator}
JOBS=${MODELOS_JOBS:-/workspaces/modelos/jobs}
BUILD=${MODELOS_BUILD:-/workspaces/core/mtp-build}
scenes=${1:?usage: device-bench.sh "scene[:seconds] ..."}
OUT=${OUT:-$REPO/results/bench}
commit=$(git -C "$REPO" rev-parse HEAD)
stamp=$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$OUT"

# Keep logs and incremental receipts even when the workflow or a scene fails.
work=${REPLAY:-${MODELOS_EVIDENCE:-/workspaces/modelos/evidence}/ci-device/${GITHUB_RUN_ID:-$stamp}-${GITHUB_RUN_ATTEMPT:-1}-${RUNNER_NAME:-local}}
mkdir -p "$work"
if [ -n "${GITHUB_OUTPUT:-}" ]; then echo "receipt=$work" >> "$GITHUB_OUTPUT"; fi
if [ -z "${REPLAY:-}" ]; then
  touch "$COORD/device-quiet"
  trap 'mv "$COORD/device-quiet" "$COORD/device-quiet.off" 2>/dev/null || true' EXIT
fi

# Time the submitted scene, excluding its build and build-lock wait. SIGTERM at
# LIMIT-15 s to the job's perf.py (or to the whole job before perf.py),
# SIGKILL of what is left at LIMIT s. Prints the bench exit.
run_scene() {
  local s=$1 LIMIT=$2 out=$3 b q p start= el termed= due late now rc
  cd "$REPO" || return 1
  setsid ./modelos bench run "$s" --wait --build "$BUILD" >> "$out.log" 2>&1 &
  b=$!
  tree() { pgrep -r D,I,R,S,T,t -g "$b"; pgrep -f "bench-$s-[0-9]"; }
  stop_tree() {
    for q in $(tree); do echo "$(date -u +%H:%M:%S) SIG$1 $q" >> "$out.log"; kill -"$1" "$q" 2>/dev/null; done
  }
  while kill -0 $b 2>/dev/null; do
    # bench prints this command after the scene build, immediately before submission.
    if [ -z "$start" ]; then
      if awk -v command="$REPO/modelos" '$1 == command && $2 == "test" { found=1 } END { exit !found }' "$out.log"; then
        start=$(date +%s)
        echo "$(date -u +%H:%M:%S) scene submitted; $LIMIT s limit starts after build" >> "$out.log"
      else
        sleep 1; continue
      fi
    fi
    el=$(( $(date +%s) - start ))
    if [ $el -ge $((LIMIT - 15)) ] && [ -z "$termed" ]; then
      termed=1
      p=$(pgrep -f "eval/perf.py $JOBS/bench-$s-[0-9]")
      if [ -n "$p" ]; then
        for q in $p; do echo "$(date -u +%H:%M:%S) $((LIMIT - 15)) s reached, SIGTERM perf.py $q" >> "$out.log"; kill -TERM "$q"; done
      else
        echo "$(date -u +%H:%M:%S) $((LIMIT - 15)) s reached before perf.py, SIGTERM job tree and bench $b" >> "$out.log"
        stop_tree TERM; kill -TERM $b
      fi
    fi
    if [ $el -ge "$LIMIT" ]; then
      stop_tree KILL
      echo "$(date -u +%H:%M:%S) $LIMIT s reached, SIGKILL bench $b" >> "$out.log"; kill -KILL $b
      break
    fi
    sleep 5
  done
  wait $b; rc=$?
  # The job does not outlive its bench client: 60 s to end by itself, then SIGTERM, 15 s later SIGKILL.
  due=$(( $(date +%s) + 60 )); late=
  while [ -n "$(tree)" ]; do
    now=$(date +%s)
    if [ $now -ge $due ] || { [ -n "$start" ] && [ $(( now - start )) -ge "$LIMIT" ]; }; then
      if [ -z "$late" ]; then
        late=1; due=$(( now + 15 )); echo "$(date -u +%H:%M:%S) job alive after its bench client, SIGTERM job tree" >> "$out.log"; stop_tree TERM
      else
        stop_tree KILL; break
      fi
    fi
    sleep 5
  done
  echo $rc
}

: > "$work/scenes.tsv"
for entry in $scenes; do
  s=${entry%%:*}; lim=${entry#*:}; [ "$lim" = "$entry" ] && lim=600
  load=$(cut -d' ' -f1-3 /proc/loadavg); avail=$(awk '/MemAvailable/{print $2}' /proc/meminfo)
  if [ -n "${REPLAY:-}" ]; then
    rc=$(cat "$work/$s.run20-status")
  else
    if [ "${RUNNER_NAME:-}" = modelos-lab ]; then
      python3 "$COORD/lab-available.py" || exit $?
    fi
    (cd "$REPO" && ./modelos bench run "$s" --dry-run --build "$BUILD" --output "$work/dry-$s") > "$work/$s.dry-run.log" 2>&1 || exit $?
    rc=$(run_scene "$s" "$lim" "$work/$s")
    echo "$rc" > "$work/$s.run20-status"
  fi
  job=$(grep -oE "bench-$s-[0-9]+" "$work/$s.log" | tail -1)
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$s" "$lim" "$rc" "$job" "$JOBS" "$load" "$avail" >> "$work/scenes.tsv"
done
result="$OUT/${stamp}-${commit:0:9}-${RUNNER_NAME:-local}.json"
python3 "$REPO/eval/ci/device-summary.py" "$work/scenes.tsv" "$result" "$commit" "$stamp" || exit $?
if [ -n "${GITHUB_OUTPUT:-}" ]; then echo "result=$result" >> "$GITHUB_OUTPUT"; fi
