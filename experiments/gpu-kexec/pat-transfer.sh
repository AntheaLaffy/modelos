#!/usr/bin/env bash
# Build or run one integrated cache-state ablation; never installs host code.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
base=${KEXEC_EXPERIMENT_DIR:-/workspaces/kexec/pat-transfer}
mkdir -p "$base"
case ${1:?build or run} in
build)
 for variant in original fixed; do
  fragment=no-pat.config;[ "$variant" != fixed ] || fragment=pat.config
  KEXEC_CONFIG_FRAGMENT="$repo/experiments/gpu-kexec/$fragment" bash "$repo/experiments/gpu-kexec/build-gpu.sh"
  mkdir -p "$base/$variant"
  cp /workspaces/kexec/build-gpu/arch/x86/boot/bzImage "$base/$variant/bzImage"
  cp /workspaces/kexec/build-gpu/vmlinux "$base/$variant/vmlinux"
  cp /workspaces/kexec/build-gpu/.config "$base/$variant/config"
 done
 ;;
run)
 for variant in original fixed; do
  image="$base/$variant/bzImage";disk="$base/$variant/payload.ext4"
  test -f "$image"
  # Preserve the shared producer disk and frozen model/cubin; replace only target.
  if [ ! -f "$disk" ]; then
   cp --reflink=auto --sparse=always /workspaces/kexec/payload.ext4 "$disk"
   debugfs -w -R 'rm /target' "$disk" > "$base/$variant/disk.log" 2>&1
   debugfs -w -R "write $image /target" "$disk" >> "$base/$variant/disk.log" 2>&1
  fi
  debugfs -R "dump /target $base/$variant/embedded-target" "$disk" >> "$base/$variant/disk.log" 2>&1
  cmp "$image" "$base/$variant/embedded-target"
 done
 for cell in 'original cold 1' 'fixed cold 1' 'original k1 1' 'fixed k1 1' 'fixed k1 2' 'original k1 2' 'fixed cold 2' 'original cold 2' 'original k1 3' 'fixed cold 3' 'fixed k1 3' 'original cold 3'; do
  read -r variant mode block <<< "$cell"
  output="$base/matrix/$variant/block-$block";mkdir -p "$output"
  flock /workspaces/gpu.lock env KEXEC_RUN_DIR="$output" KEXEC_TARGET_IMAGE="$base/$variant/bzImage" KEXEC_PAYLOAD_DISK="$base/$variant/payload.ext4" python3 "$repo/experiments/gpu-kexec/run-gpu.py" "$mode" > "$output/$mode-controller.log" 2>&1
  echo "$cell PASS"
  if [ -e /workspaces/kexec/GPU_NEEDS_HOST_REBOOT ]; then exit 2; fi
 done
 python3 "$repo/experiments/gpu-kexec/analyze-pat.py" "$base/matrix" > "$base/samples.csv" 2> "$base/summary.txt"
 ;;
*) exit 2;;
esac
