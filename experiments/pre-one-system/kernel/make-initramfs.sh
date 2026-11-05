#!/usr/bin/env bash
# BusyBox is used only by baseline/tiny reference boots, never no-user profiles.
set -euo pipefail
build=${BUILD_ROOT:-/workspaces/build}
root=$build/baseline-rootfs
mkdir -p "$root"/{bin,dev,proc,sys}
cp "${BUSYBOX:-/usr/bin/busybox}" "$root/bin/busybox"
cat > "$root/init" <<'INIT'
#!/bin/busybox sh
/bin/busybox mount -t proc proc /proc
echo "MODELOS_BASELINE_READY uptime=$(/bin/busybox cat /proc/uptime)"
/bin/busybox reboot -f
INIT
chmod +x "$root/init"
[ -e "$root/dev/console" ] || mknod "$root/dev/console" c 5 1
(cd "$root" && find . -print0 | cpio --null -o --format=newc | gzip -9) > "$build/baseline-initramfs.cpio.gz"
