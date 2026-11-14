#!/usr/bin/env bash
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
base=${KEXEC_LINUX_DIR:-/workspaces/kexec/linux-handoff}
case ${1:?build or run} in
build)
 if [ -d "$base" ] && [ -n "$(find "$base" -name result.json -print -quit)" ]; then echo "Use a fresh KEXEC_LINUX_DIR; recorded samples exist" >&2;exit 2;fi
 mkdir -p "$base/module" "$base/root" "$base/disk"
 test "$(git -C /workspaces/kexec/linux-stock rev-parse HEAD)" = 2ff600d29ee478d0a8d46ef8a58afb5e038fe692
 cp "$repo/experiments/gpu-kexec/linux-region.c" "$base/module/"
 printf 'obj-m += linux-region.o\n' > "$base/module/Makefile"
 make -C /workspaces/kexec/linux-stock O=/workspaces/kexec/build-stock M="$base/module" -j4 modules
 cp -a /workspaces/kexec/gpu-root/. "$base/root/"
 inputs=/workspaces/kexec/pinned-l1-inputs
 layout=$(sha256sum "$inputs/serve/qwen.h" | cut -c1-16)
 for name in request-reference linux-request; do
  gcc -O2 -Wall -Wextra -DREQUEST_LAYOUT_TAG=0x${layout}ULL -I"$inputs/serve" -I/workspaces/kexec/linux-modelos/init/modelos_l1 -I/workspaces/kexec/build-gpu/init/modelos_l1 "$repo/experiments/gpu-kexec/$name.c" -ldl -o "$base/root/$name"
 done
 cp "$base/module/linux-region.ko" "$base/root/"
 cp "$repo/experiments/gpu-kexec/linux-init.sh" "$base/root/init";chmod +x "$base/root/init"
 (cd "$base/root";find . -print0 | cpio --null -o -H newc 2>/dev/null | gzip -1) > "$base/disk/linux-init.cpio.gz"
 cp /workspaces/kexec/build-stock/arch/x86/boot/bzImage "$base/disk/stock"
 truncate -s 256M "$base/handoff.ext4"
 /usr/sbin/mkfs.ext4 -q -F -d "$base/disk" "$base/handoff.ext4"
 sha256sum "$base/disk/linux-init.cpio.gz" "$base/disk/stock" "$base/handoff.ext4" > "$base/SHA256SUMS"
 ;;
run)
 if find "$base" -name result.json -print -quit | grep -q .; then echo "Use a fresh KEXEC_LINUX_DIR; recorded samples exist" >&2;exit 2;fi
 pids=()
 for cell in 'linux 8 1' 'modelos 8 1' 'modelos 32 1' 'linux 32 1' 'linux 32 2' 'modelos 32 2' 'modelos 8 2' 'linux 8 2' 'modelos 32 3' 'linux 8 3' 'modelos 8 3' 'linux 32 3'; do
  read -r receiver emitted block <<< "$cell"
  out="$base/$receiver-$emitted/block-$block";mkdir -p "$out"
  image=/workspaces/kexec/request-state/disk-files/target
  [ "$receiver" != linux ] || image="$base/disk/stock"
  (
  flock /workspaces/gpu.lock env KEXEC_RECEIVER="$receiver" KEXEC_REQUEST_DIR="$base" KEXEC_REQUEST="restore:$emitted" KEXEC_INITRD="$base/disk/linux-init.cpio.gz" KEXEC_HANDOFF_DISK="$base/handoff.ext4" KEXEC_TARGET_IMAGE="$image" KEXEC_PAYLOAD_DISK=/workspaces/kexec/request-state/payload.ext4 KEXEC_RUN_DIR="$out" python3 "$repo/experiments/gpu-kexec/run-gpu.py" k1 > "$out/controller.log" 2>&1
  echo "$cell PASS"
  [ ! -e /workspaces/kexec/GPU_NEEDS_HOST_REBOOT ] || exit 2
  ) &
  pids+=("$!")
  sleep 1
 done
 for pid in "${pids[@]}";do wait "$pid";done
 mkdir -p "$base/corrupt"
 set +e
 flock /workspaces/gpu.lock env KEXEC_RECEIVER=linux KEXEC_REQUEST_DIR="$base" KEXEC_REQUEST=restore:8 KEXEC_CORRUPT_REQUEST=1 KEXEC_INITRD="$base/disk/linux-init.cpio.gz" KEXEC_HANDOFF_DISK="$base/handoff.ext4" KEXEC_TARGET_IMAGE="$base/disk/stock" KEXEC_PAYLOAD_DISK=/workspaces/kexec/request-state/payload.ext4 KEXEC_RUN_DIR="$base/corrupt" python3 "$repo/experiments/gpu-kexec/run-gpu.py" k1 > "$base/corrupt/controller.log" 2>&1
 result=$?
 set -e
 echo "Linux corruption control exit=$result"
 [ "$result" = 1 ]
 echo LINUX_HANDOFF_MATRIX_COMPLETE
 ;;
*)exit 2;;
esac
