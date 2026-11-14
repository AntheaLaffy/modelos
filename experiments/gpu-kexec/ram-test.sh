#!/usr/bin/env bash
# KHO mechanism prerequisite only; no VFIO devices and no GPU access.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
kind=${1:-stock}
case "$kind" in stock|modelos) ;; *) exit 2;; esac
base=/workspaces/kexec
src="$base/linux-stock"
out="$base/build-stock"
mkdir -p "$base/probe" "$base/ram-root/bin" "$base/ram-root/dev" "$base/ram-root/proc" "$base/ram-root/sys"
cp "$repo/experiments/gpu-kexec/probe.c" "$repo/experiments/gpu-kexec/Makefile" "$base/probe/"
make -C "$src" O="$out" modules_prepare
cp "$out/vmlinux.symvers" "$out/Module.symvers"
make -C "$src" O="$out" M="$base/probe" modules
root="$base/ram-root"
cp /bin/busybox "$root/bin/"
for x in sh mount insmod poweroff echo cat; do ln -sf busybox "$root/bin/$x"; done
cp /sbin/kexec "$root/bin/kexec"
while read -r dep; do if [ -f "$dep" ]; then cp --parents "$dep" "$root"; fi; done < <(ldd /sbin/kexec | grep -oE '/[^ ()]+' | sort -u)
cp "$base/probe/probe.ko" "$root/"
echo "$kind" > "$root/receiver-kind"
cat > "$root/init" <<'INIT'
#!/bin/sh
export PATH=/bin
mount -t proc proc /proc
mount -t sysfs sysfs /sys
mount -t devtmpfs devtmpfs /dev
case "$(cat /proc/cmdline)" in
 *phase=warm*) insmod /probe.ko expect_warm=1;;
 *) insmod /probe.ko;;
esac
if [ "$?" != 0 ]; then echo RAM_PROBE_FAILED; poweroff -f; fi
case "$(cat /proc/cmdline)" in
 *phase=warm*) echo KEXEC_WARM_DONE; poweroff -f;;
 *)
 mount -t debugfs debugfs /sys/kernel/debug
 echo 1 > /sys/kernel/debug/kho/out/finalize
 args=
 [ "$(cat /receiver-kind)" != stock ] || args=--initrd=/warm.cpio.gz
 kexec -s -l /target $args --append='console=ttyS0 earlyprintk=serial,ttyS0,115200 keep_bootcon kho=on kho_scratch=256M reserve_mem=2M:4096:modelos-image phase=warm panic=-1' || { echo KEXEC_LOAD_FAILED; poweroff -f; }
 echo KEXEC_EXEC_BEGIN
 kexec -e
 echo KEXEC_EXEC_FAILED
 poweroff -f;;
esac
INIT
chmod +x "$root/init"
(cd "$root"; find . ! -path ./target ! -path ./warm.cpio.gz -print0 | cpio --null -o -H newc 2>/dev/null | gzip -1) > "$base/warm.cpio.gz"
cp "$base/warm.cpio.gz" "$root/warm.cpio.gz"
target="$out/arch/x86/boot/bzImage"
[ "$kind" = stock ] || target="$base/build-modelos/arch/x86/boot/bzImage"
cp "$target" "$root/target"
(cd "$root"; find . -print0 | cpio --null -o -H newc 2>/dev/null | gzip -1) > "$base/cold.cpio.gz"
set +e
timeout 30 qemu-system-x86_64 -machine q35,accel=kvm -cpu host -smp 4 -m 4096 -nographic -no-reboot -monitor none -net none -kernel "$out/arch/x86/boot/bzImage" -initrd "$base/cold.cpio.gz" -append 'console=ttyS0 kho=on kho_scratch=256M reserve_mem=2M:4096:modelos-image panic=-1' > "$base/ram-boot.log" 2>&1

status=$?
set -e
if [ "$kind" = modelos ]; then
 grep -q "kho_boot=1" "$base/ram-boot.log"
 grep -q "KEXEC_RAM_PASS" "$base/ram-boot.log"
 grep -q "MODELOS_READY" "$base/ram-boot.log"
else exit "$status"; fi
