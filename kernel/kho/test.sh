#!/usr/bin/env bash
# RAM-only stock-style producer -> trimmed receiver; no GPU/devices/network.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
src=${LINUX_SRC:-/workspaces/src/linux}
base=${BUILD_ROOT:-/workspaces/build}
producer="$base/modelos-kho-producer"
receiver="$base/modelos-kho-receiver"
testout="$base/modelos-kho-test"
root="$testout/root"
test ! -e "$src/init/modelos_kho_verify.c"
saved=$(mktemp /workspaces/logs/kho-init-makefile.XXXX)
cp "$src/init/Makefile" "$saved"
cleanup(){ cp "$saved" "$src/init/Makefile"; rm -f "$src/init/modelos_kho_verify.c" "$saved"; }
trap cleanup EXIT
mkdir -p "$testout"
cp "$receiver/.config" "$testout/.config"
cp "$repo/kernel/kho/verify.c" "$src/init/modelos_kho_verify.c"
printf '\nobj-$(CONFIG_KEXEC_HANDOVER_RECEIVER) += modelos_kho_verify.o\n' >> "$src/init/Makefile"
make -C "$src" O="$testout" LLVM=1 olddefconfig
make -C "$src" O="$testout" LLVM=1 -j4 bzImage
cleanup
trap - EXIT
mkdir -p "$testout/probe" "$root/bin" "$root/dev" "$root/proc" "$root/sys"
cp "$repo/kernel/kho/verify.c" "$testout/probe/"
printf 'obj-m := verify.o\n' > "$testout/probe/Makefile"
make -C "$src" O="$producer" LLVM=1 modules_prepare
cp "$producer/vmlinux.symvers" "$producer/Module.symvers"
make -C "$src" O="$producer" LLVM=1 M="$testout/probe" modules
cp /usr/bin/busybox "$root/bin/"
for x in sh mount insmod poweroff echo; do ln -sf busybox "$root/bin/$x"; done
cc -static -O2 -Wall -Wextra "$repo/kernel/kho/load.c" -o "$root/bin/guest-kexec"
cp "$testout/probe/verify.ko" "$root/verify.ko"
cp "$testout/arch/x86/boot/bzImage" "$root/target"
cat > "$root/init" <<'INIT'
#!/bin/sh
export PATH=/bin
mount -t proc proc /proc
mount -t sysfs sysfs /sys
mount -t devtmpfs devtmpfs /dev
insmod /verify.ko || { echo MODELOS_KHO_PRODUCER_FAIL; poweroff -f; }
mount -t debugfs debugfs /sys/kernel/debug
echo 1 > /sys/kernel/debug/kho/out/finalize || { echo MODELOS_KHO_FINALIZE_FAIL; poweroff -f; }
guest-kexec /target 'console=ttyS0,115200 earlyprintk=serial,ttyS0,115200 kho=on reserve_mem=2M:4096:modelos-image panic=-1' || echo MODELOS_KHO_LOAD_FAIL
poweroff -f
INIT
chmod +x "$root/init"
(cd "$root"; find . -print0 | cpio --null -o -H newc 2>/dev/null | gzip -1) > "$testout/cold.cpio.gz"
exec python3 "$repo/kernel/kho/run.py" "$producer/arch/x86/boot/bzImage" "$testout/cold.cpio.gz" "$testout"
