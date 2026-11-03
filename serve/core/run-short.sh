#!/usr/bin/env bash
# One short guest at a time; never queue ahead of kernels (operator quote 58).
set -u
repo=$(cd "$(dirname "$0")/../.." && pwd)
while :; do
 if pgrep -f 'python3 .*serve/kernels/.*(guest|run)' >/dev/null;then sleep 5;continue;fi
 (
  exec 9>/workspaces/gpu.lock
  flock -n 9 || exit 75
  if pgrep -f 'python3 .*serve/kernels/.*(guest|run)' >/dev/null;then exit 75;fi
  python3 "$repo/serve/core/smoke.py" "$@"
 )
 status=$?
 if [ "$status" != 75 ];then exit "$status";fi
 sleep 5
done
