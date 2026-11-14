#!/usr/bin/env bash
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
b=${KEXEC_LINUX_DIR:-/workspaces/kexec/linux-handoff}
case ${1:?build or run} in
build)
 if [ -d "$b/diskroot-8" ] && [ -n "$(find "$b/diskroot-8" -name result.json -print -quit)" ]; then echo "Use a fresh KEXEC_LINUX_DIR; recorded disk-root samples exist" >&2;exit 2;fi
 test -x "$b/root/linux-request"
 mkdir -p "$b/tiny"/{bin,dev,root}
 cp /bin/busybox "$b/tiny/bin/"
 for name in sh mount switch_root poweroff;do ln -sf busybox "$b/tiny/bin/$name";done
 cp "$repo/experiments/gpu-kexec/diskroot-init.sh" "$b/tiny/init";chmod +x "$b/tiny/init"
 (cd "$b/tiny";find . -print0 | cpio --null -o -H newc 2>/dev/null | gzip -1) > "$b/root/linux-init.cpio.gz"
 cp "$b/disk/stock" "$b/root/stock"
 truncate -s 1G "$b/diskroot.ext4"
 /usr/sbin/mkfs.ext4 -q -F -d "$b/root" "$b/diskroot.ext4"
 sha256sum "$b/root/linux-init.cpio.gz" "$b/root/linux-request" "$b/root/linux-region.ko" "$b/diskroot.ext4" > "$b/DISKROOT-SHA256SUMS"
 ;;
run)
 block=${2:?repetition number};case "$block" in 1|2|3);;*)exit 2;;esac
 out="$b/diskroot-8/block-$block";mkdir -p "$out"
 [ ! -f "$out/k1-latest.json" ] || { echo "Recorded sample exists" >&2;exit 2; }
 flock /workspaces/gpu.lock env KEXEC_RECEIVER=linux KEXEC_REQUEST_DIR="$b" KEXEC_REQUEST=restore:8 KEXEC_INITRD="$b/disk/linux-init.cpio.gz" KEXEC_HANDOFF_DISK="$b/diskroot.ext4" KEXEC_TARGET_IMAGE="$b/disk/stock" KEXEC_PAYLOAD_DISK=/workspaces/kexec/request-state/payload.ext4 KEXEC_RUN_DIR="$out" python3 "$repo/experiments/gpu-kexec/run-gpu.py" k1 > "$out/controller.log" 2>&1
 echo "diskroot 8 $block PASS"
 ;;
*)exit 2;;
esac
