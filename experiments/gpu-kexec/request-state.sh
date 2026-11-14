#!/usr/bin/env bash
# One integrated GPU-generated request-state handoff comparison.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
base=${KEXEC_REQUEST_DIR:-/workspaces/kexec/request-state}
mkdir -p "$base"
if find "$base" -name result.json -print -quit | grep -q .; then
 echo "Existing samples: use a fresh KEXEC_REQUEST_DIR to preserve measured artifacts" >&2;exit 2
fi
case ${1:?build or run} in
build)
 bash "$repo/experiments/gpu-kexec/build-gpu.sh"
 bash "$repo/experiments/gpu-kexec/build-producer.sh"
 KEXEC_PACK_DIR="$base" bash "$repo/experiments/gpu-kexec/pack-gpu.sh"
 ;;
run)
 for cell in 'restore 8 1' 'replay 8 1' 'restore 32 1' 'replay 32 1' 'replay 32 2' 'restore 32 2' 'replay 8 2' 'restore 8 2' 'restore 32 3' 'replay 8 3' 'restore 8 3' 'replay 32 3'; do
  read -r action emitted block <<< "$cell"
  output="$base/$action-$emitted/block-$block";mkdir -p "$output"
  flock /workspaces/gpu.lock env KEXEC_REQUEST_DIR="$base" KEXEC_REQUEST="$action:$emitted" KEXEC_INITRD="$base/warm-init.cpio.gz" KEXEC_TARGET_IMAGE="$base/disk-files/target" KEXEC_PAYLOAD_DISK="$base/payload.ext4" KEXEC_RUN_DIR="$output" python3 "$repo/experiments/gpu-kexec/run-gpu.py" k1 > "$output/controller.log" 2>&1
  echo "$cell PASS"
  if [ -e /workspaces/kexec/GPU_NEEDS_HOST_REBOOT ]; then exit 2; fi
 done
 mkdir -p "$base/corrupt"
 set +e
 flock /workspaces/gpu.lock env KEXEC_REQUEST_DIR="$base" KEXEC_REQUEST=restore:8 KEXEC_CORRUPT_REQUEST=1 KEXEC_INITRD="$base/warm-init.cpio.gz" KEXEC_TARGET_IMAGE="$base/disk-files/target" KEXEC_PAYLOAD_DISK="$base/payload.ext4" KEXEC_RUN_DIR="$base/corrupt" python3 "$repo/experiments/gpu-kexec/run-gpu.py" k1 > "$base/corrupt/controller.log" 2>&1
 result=$?
 set -e
 echo "corrupted-state control exit=$result"
 python3 "$repo/experiments/gpu-kexec/analyze-request.py" "$base" > "$base/samples.csv" 2> "$base/summary.txt"
 ;;
*) exit 2;;
esac
