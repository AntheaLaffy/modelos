#!/usr/bin/env bash
# One short guest at a time; yield to serve and kernels (operator quote 58).
set -u
repo=$(cd "$(dirname "$0")/../.." && pwd)
entry=smoke.py
python=python3
if [ "${1:-}" = cold ];then entry=cold-start.py;shift;fi
if [ "${1:-}" = production ];then entry=production-smoke.py;python=/workspaces/venvs/perf-sglang/bin/python;shift;fi
if [ "${1:-}" = launch ];then entry=launch-smoke.py;python=/workspaces/venvs/perf-sglang/bin/python;shift;fi
while :; do
 if pgrep -f 'python[0-9.]* .*serve/(kernels|gpu-l1/production)/.*' >/dev/null;then sleep 5;continue;fi
 (
  exec 9>/workspaces/gpu.lock
  flock 9 || exit 75
  if pgrep -f 'python[0-9.]* .*serve/(kernels|gpu-l1/production)/.*' >/dev/null;then exit 75;fi
  "$python" "$repo/serve/core/$entry" "$@"
 )
 status=$?
 if [ "$status" != 75 ];then exit "$status";fi
 sleep 5
done
