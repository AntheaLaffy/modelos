#!/usr/bin/env bash
# run.sh OUT : capture Strata's window and draft-head Programs of every row count on the
# Flash 128/128 prompt, then build the Program family from that one capture.
# Each stage leaves OUT/<stage>.exit; a rerun skips stages that already passed.
set -uo pipefail
O=${1:?output directory}
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=/workspaces/repository
mkdir -p "$O"
stage() {
  local name=$1; shift
  if [ "$(cat "$O/$name.exit" 2>/dev/null)" = 0 ]; then return 0; fi
  echo "STAGE $name $(date -u +%FT%TZ)"
  (cd "$REPO" && "$@") >"$O/$name.log" 2>&1
  local rc=$?
  echo $rc >"$O/$name.exit"
  [ $rc = 0 ] || { echo "STAGE $name failed $rc"; exit $rc; }
}
stage recorder python3 "$HERE/recorder.py" --out "$O/recorder"
stage guest env PYTHONPATH="$REPO" python3 "$HERE/guest.py" --eval-launcher "$REPO/serve/eval/guest.py" \
  --disk /workspaces/models/strata-resident/iq3_s/pack-iq3_s-ed59f920.raw \
  --model-config /workspaces/models/strata-resident/iq3_s/model-config.json \
  --memory-mib 32768 --resident-required --headroom-gib 0.5 --prefill 512 --slots 4 --slot-context 8192 --context 8192 \
  --engine-path /workspaces/build/core-strata/annotated-build/strata --capture --mode matrix \
  --capture-window --window-target rows --initial-state \
  --prompt-ids /workspaces/core/mtp-family/flash-step-128-128-ids.json --output-tokens 128 \
  --recorder "$O/recorder/recorder.so" --timeout 3600
RUN=$(grep -m1 '^STRATA_RUN ' "$O/guest.log" | cut -d' ' -f2)
[ -d "$RUN/capture" ] || { echo "no capture run"; exit 1; }
echo "$RUN" >"$O/run.txt"
stage state python3 tools/offload/capture_state.py --recording "$(ls "$RUN"/capture/events-*.bin | head -1)" --output "$O/state"
stage program python3 tools/offload/capture_program.py --state "$O/state/image.json" --output "$O/streams.json"
stage frames python3 tools/offload/capture_frames.py --streams "$O/streams.json" --output "$O/frames"
stage banks python3 -m tools.offload.capture_banks --frames "$O/frames" --output "$O/banks"
stage link python3 tools/offload/link_programs.py --frames "$O/frames/image.json" --output "$O/programs"
stage family python3 tools/offload/program_family.py --state "$O/state/image.json" \
  --sibling-state /workspaces/build/core-strata/runs/20261105T043105Z-matrix/capture/image.json \
  --streams "$O/streams.json" --programs "$O/programs" --banks "$O/banks" \
  --data /workspaces/core/fresh-data-logical-r1.json --live /workspaces/core/flash-live-bindings-r1/image.json \
  --run "$RUN" --output "$O/family"
echo "DONE $(date -u +%FT%TZ)"
