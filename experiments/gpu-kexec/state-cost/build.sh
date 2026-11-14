#!/bin/bash
set -euo pipefail
repo=$(cd "$(dirname "$0")/../../.."&&pwd)
base=/workspaces/kexec;work=$base/state-cost;src=$base/linux-modelos
pin=951e219108bc4933be0697efffa40c8f44ffe164
[ "$(git -C "$src" rev-parse HEAD)" = "$pin" ] || { echo "Use measured Linux pin $pin in $src" >&2; exit 1; }
git -C "$src" diff --quiet HEAD --
mkdir -p "$work/target" "$work/override-root"
for mode in modelos linux;do
 out=$base/build-state-cost-$mode-3
 [ "$mode" != linux ] || out=$base/build-state-cost-linux-3
 mkdir -p "$out"
 cp "$repo/experiments/gpu-kexec/experiments/state-cost/$mode.config" "$out/.config"
 make -C "$src" O="$out" LOCALVERSION= olddefconfig
 make -C "$src" O="$out" LOCALVERSION= -j4 bzImage
 cp "$out/arch/x86/boot/bzImage" "$work/target/$mode"
done
cat > "$work/override-root/init" <<'INIT'
#!/bin/sh
export PATH=/bin LD_LIBRARY_PATH=/usr/lib
mount -t proc proc /proc;mount -t sysfs sysfs /sys;mount -t devtmpfs devtmpfs /dev
mkdir -p /payload /handoff /sys/kernel/debug
mount -t ext4 -o ro /dev/vda /payload || { echo KEXEC_DPS_SETUP_FAIL;poweroff -f; }
mount -t ext4 -o ro /dev/vdb /handoff || { echo KEXEC_DPS_SETUP_FAIL;poweroff -f; }
receiver=modelos;policy=eager;busy_arg=
for arg in $(cat /proc/cmdline);do case "$arg" in receiver=*)receiver=${arg#receiver=};; tcp_policy=*)policy=${arg#tcp_policy=};; tcp_busy_probe=1)busy_arg=modelos_kexec_busy_probe;;esac;done
mount -t debugfs debugfs /sys/kernel/debug;echo 1 > /sys/kernel/debug/kho/out/finalize
echo KEXEC_DPS_LOAD_BEGIN
initrd_arg=
[ "$receiver" != linux ] || initrd_arg=--initrd=/handoff/linux.cpio.gz
kexec -s -l /handoff/$receiver $initrd_arg --append="console=ttyS0 earlyprintk=serial,ttyS0,115200 keep_bootcon printk.time=1 kho=on reserve_mem=1M:2M:modelos-dps reserve_mem=2M:2M:modelos-free modelos_reclaim_buddy efi=noruntime panic=-1 nokaslr ip=10.0.2.15::10.0.2.2:255.255.255.0:modelos:eth0:off modelos_tcp_policy=$policy $busy_arg" || { echo KEXEC_DPS_SETUP_FAIL;poweroff -f; }
echo KEXEC_DPS_LOAD_END
insmod /nvidia.ko NVreg_DynamicPowerManagement=0x00 modelos_keep_gpu=1 || { echo KEXEC_DPS_SETUP_FAIL;poweroff -f; }
insmod /nvidia-uvm.ko || { echo KEXEC_DPS_SETUP_FAIL;poweroff -f; }
mknod /dev/nvidiactl c 195 255;mknod /dev/nvidia0 c 195 0
major=$(awk '$2=="nvidia-uvm" {print $1}' /proc/devices)
[ -z "$major" ] || mknod /dev/nvidia-uvm c "$major" 0
/bin/busybox ifconfig eth0 10.0.2.15 netmask 255.255.255.0 up
/dps-producer /payload/weights.bin /payload/tma.cubin tma /lib/firmware/dps.bin 32 0 &
n=0
while [ ! -f /lib/firmware/dps.bin ] && [ "$n" -lt 18000 ];do /bin/busybox sleep 0.01;n=$((n+1));done
[ -f /lib/firmware/dps.bin ] || { echo KEXEC_DPS_SETUP_FAIL;poweroff -f; }
insmod /publish.ko || { echo KEXEC_DPS_SETUP_FAIL;poweroff -f; }
echo KEXEC_EXEC_BEGIN
kexec -e
echo KEXEC_DPS_SETUP_FAIL
poweroff -f
INIT
chmod +x "$work/override-root/init"
cat "$base/tcp/init.cpio.gz" > "$work/init.cpio.gz"
(cd "$work/override-root";find . -print0|cpio --null -o -H newc 2>/dev/null|gzip -1) >> "$work/init.cpio.gz"
cp "$base/tcp/target/linux.cpio.gz" "$work/target/"
truncate -s 64M "$work/target.ext4";mkfs.ext4 -q -F -d "$work/target" "$work/target.ext4"
test -e "$work/data.ext4" || ln "$base/continuation/data.ext4" "$work/data.ext4"
sha256sum "$work/init.cpio.gz" "$work/target.ext4" "$work/target/modelos" "$work/target/linux" > "$work/SHA256SUMS"
