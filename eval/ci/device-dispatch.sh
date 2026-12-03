#!/bin/bash
# The runner's cron invokes this once per GPU per UTC hour.
set -euo pipefail
export PATH=/usr/local/bin:/usr/bin:/bin
GH_TOKEN="$(cat /run/coder-owner-workspace-auth/github-token)"
export GH_TOKEN
device=${1:?GPU runner name}
state=/workspaces/.agent-state/actions-runner/device-schedule
mkdir -p "$state"
exec 9>"$state/$device.lock"
flock 9
hour=$(date -u +%Y-%m-%dT%H:00:00Z)
receipt="$state/$device-$(date -u -d "$hour" +%Y%m%dT%H).dispatched"
if [ -e "$receipt" ]; then
  echo "$hour $device already dispatched locally"
  exit 0
fi
repo=yunwei37/modelos
runs=$(gh run list -R "$repo" -w device-bench.yml --created ">=$hour" --limit 100 --json databaseId,displayTitle)
# Old runs have no device in their title; identify those by their job labels.
rows=$(python3 -c 'import json,sys; [print(str(r["databaseId"])+"\t"+r["displayTitle"]) for r in json.load(sys.stdin)]' <<< "$runs")
while IFS=$'\t' read -r id title; do
  [ -n "$id" ] || continue
  if [[ "$title" == *"($device,"* ]]; then
    echo "$hour $device already has run $id"
    exit 0
  fi
  if [ "$title" = 'Device benchmark' ]; then
    labels=$(gh api "repos/$repo/actions/runs/$id/jobs" --jq '.jobs[].labels[]')
    if grep -Fxq "$device" <<< "$labels"; then
      echo "$hour $device already has run $id"
      exit 0
    fi
  fi
done <<< "$rows"
gh workflow run device-bench.yml -R "$repo" --ref main -f device="$device" -f part=hourly
printf '%s %s\n' "$hour" "$device" > "$receipt"
echo "$hour $device dispatched hourly batch"
