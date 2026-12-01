#!/bin/bash
# Device benchmark, run only by .github/workflows/device-bench.yml (manual trigger).
# Usage: eval/ci/device-bench.sh "<scene[:seconds]> ..."   (seconds default to 600)
# Writes results/bench/<UTC date>-<commit>.json: per scene the job id, commit, completed requests,
# first token, throughput, time per token, host load and MemAvailable. Numbers and conditions only.
# DRY_RUN=1: parse the scene list and write the result file without GPU, freeze or bench run;
# DRY_JOBS=<dir> then names a jobs directory to read done.json from, DRY_JOB=<job id> the job.
set -u
REPO=$(cd "$(dirname "$0")/../.." && pwd)
COORD=${COORD:-/workspaces/.agent-state/coordinator}
JOBS=${MODELOS_JOBS:-/workspaces/modelos/jobs}
BUILD=${MODELOS_BUILD:-/workspaces/core/mtp-build}
DRY=${DRY_RUN:-}
scenes=${1:?usage: device-bench.sh "scene[:seconds] ..."}
OUT=${OUT:-$REPO/results/bench}
commit=$(git -C "$REPO" rev-parse HEAD)
stamp=$(date -u +%Y%m%dT%H%M%SZ)
work=$(mktemp -d)
mkdir -p "$OUT"

total=0
for entry in $scenes; do
  lim=${entry#*:}; [ "$lim" = "$entry" ] && lim=600
  total=$(( total + lim ))
done

if [ -z "$DRY" ]; then
  # GPU turn: only ModelOS's turn, with room for every scene and the teardown.
  read -r turn left < <(bash "$COORD/turn.sh")
  [ "$turn" = modelos ] && [ "$left" -ge $(( total / 60 + 5 )) ] || { echo "$turn turn, $left min left: no run"; exit 1; }
  [ -e /dev/vfio/14 ] && exec 9<>/dev/vfio/14 || { echo "VFIO group 14 cannot be opened"; exit 1; }
  # Quiet pod: builds and tests are killed by exact pid, agents stopped and continued afterwards.
  touch "$COORD/device-quiet"
  ps -eo pid=,comm= | awk '$2 ~ /^(rustc|cargo)$/ || $2 ~ /-[0-9a-f]{16}$/ {print $1}' > "$work/killed.pids"
  xargs -r kill -9 < "$work/killed.pids" 2>/dev/null
  ps -eo pid=,args= | grep -E "claude -p" | grep -v grep | awk '{print $1}' > "$work/frozen.pids"
  xargs -r kill -STOP < "$work/frozen.pids" 2>/dev/null
  resume() { xargs -r kill -CONT < "$work/frozen.pids" 2>/dev/null; mv "$COORD/device-quiet" "$COORD/device-quiet.off" 2>/dev/null; }
  trap resume EXIT
fi

# One scene, SIGTERM at LIMIT-120 s to the job's perf.py (or to the whole job before perf.py),
# SIGKILL of what is left at LIMIT s. Prints the bench exit.
run_scene() {
  local s=$1 LIMIT=$2 out=$3 b q p start el termed= due late now rc
  cd "$REPO" || return 1
  start=$(date +%s)
  ./modelos bench run "$s" --wait --build "$BUILD" > "$out.log" 2>&1 &
  b=$!
  tree() { pgrep -f "bench-$s-[0-9]"; }
  stop_tree() {
    for q in $(tree); do echo "$(date -u +%H:%M:%S) SIG$1 $q" >> "$out.log"; kill -"$1" "$q" 2>/dev/null; done
  }
  while kill -0 $b 2>/dev/null; do
    el=$(( $(date +%s) - start ))
    if [ $el -ge $((LIMIT - 120)) ] && [ -z "$termed" ]; then
      termed=1
      p=$(pgrep -f "eval/perf.py $JOBS/bench-$s-[0-9]")
      if [ -n "$p" ]; then
        for q in $p; do echo "$(date -u +%H:%M:%S) $((LIMIT - 120)) s reached, SIGTERM perf.py $q" >> "$out.log"; kill -TERM "$q"; done
      else
        echo "$(date -u +%H:%M:%S) $((LIMIT - 120)) s reached before perf.py, SIGTERM job tree and bench $b" >> "$out.log"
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
    if [ $now -ge $due ] || [ $(( now - start )) -ge "$LIMIT" ]; then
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
  if [ -n "$DRY" ]; then
    rc=dry-run; job=${DRY_JOB:-}; jobs=${DRY_JOBS:-$JOBS}
  else
    rc=$(run_scene "$s" "$lim" "$work/$s")
    job=$(grep -oE "bench-$s-[0-9]+" "$work/$s.log" | tail -1); jobs=$JOBS
  fi
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$s" "$lim" "$rc" "$job" "$jobs" "$load" "$avail" >> "$work/scenes.tsv"
done

python3 - "$work/scenes.tsv" "$OUT/${stamp}-${commit:0:9}.json" "$commit" "$stamp" "${DRY:+1}" <<'PY'
import json, sys
tsv, out, commit, stamp, dry = sys.argv[1:]

def find(o, k):
    if isinstance(o, dict):
        if k in o and not isinstance(o[k], (dict, list)):
            return o[k]
        for key, v in o.items():
            if key != "configuration":
                r = find(v, k)
                if r is not None:
                    return r
    elif isinstance(o, list):
        for x in o:
            r = find(x, k)
            if r is not None:
                return r
    return None

def first(d, *keys):
    for k in keys:
        v = find(d, k)
        if v is not None:
            return k, v
    return None, None

scenes = []
for line in open(tsv):
    s, lim, rc, job, jobs, load, avail = line.rstrip("\n").split("\t")
    rec = {"scene": s, "limit_seconds": int(lim), "bench_exit": rc, "job": job or None,
           "host_load": load, "mem_available_kib": int(avail)}
    try:
        d = json.load(open(f"{jobs}/{job}/done.json"))
    except Exception:
        d = None
    if d is not None:
        rec["commit"] = d.get("commit")
        for name, keys in (("complete", ("complete", "complete_streams")),
                           ("requests", ("requests",)),
                           ("first_token", ("ttft_p50_ms", "client_ttft_s")),
                           ("throughput", ("output_tokens_per_second", "goodput_rps_with_exact")),
                           ("time_per_token", ("tpot_p50_ms",))):
            k, v = first(d, *keys)
            rec[name] = {"field": k, "value": v} if k else None
    scenes.append(rec)
json.dump({"commit": commit, "time": stamp, "dry_run": bool(dry), "scenes": scenes},
          open(out, "w"), indent=2)
print(out)
PY
