#!/bin/sh
export PATH=/bin LD_LIBRARY_PATH=/usr/lib
mount -t proc proc /proc;mount -t sysfs sysfs /sys;mount -t devtmpfs devtmpfs /dev
mkdir -p /payload /handoff /sys/kernel/debug
mount -t ext4 -o ro /dev/vda /payload || { echo KEXEC_DPS_SETUP_FAIL;poweroff -f; }
mount -t ext4 -o ro /dev/vdb /handoff || { echo KEXEC_DPS_SETUP_FAIL;poweroff -f; }
mode=tma
for arg in $(cat /proc/cmdline);do case "$arg" in dps_copy=*)mode=${arg#dps_copy=};;esac;done
mount -t debugfs debugfs /sys/kernel/debug;echo 1 > /sys/kernel/debug/kho/out/finalize
echo KEXEC_DPS_LOAD_BEGIN
kexec -s -l /handoff/target --append='console=ttyS0 earlyprintk=serial,ttyS0,115200 keep_bootcon printk.time=1 kho=on reserve_mem=1M:2M:modelos-dps efi=noruntime panic=-1 nokaslr' || { echo KEXEC_DPS_SETUP_FAIL;poweroff -f; }
echo KEXEC_DPS_LOAD_END
insmod /nvidia.ko NVreg_DynamicPowerManagement=0x00 modelos_keep_gpu=1 || { echo KEXEC_DPS_SETUP_FAIL;poweroff -f; }
insmod /nvidia-uvm.ko || { echo KEXEC_DPS_SETUP_FAIL;poweroff -f; }
mknod /dev/nvidiactl c 195 255;mknod /dev/nvidia0 c 195 0
major=$(awk '$2=="nvidia-uvm" {print $1}' /proc/devices)
[ -z "$major" ] || mknod /dev/nvidia-uvm c "$major" 0
/dps-producer /payload/weights.bin /payload/$mode.cubin "$mode" /lib/firmware/dps.bin &
n=0
while [ ! -f /lib/firmware/dps.bin ] && [ "$n" -lt 180 ];do sleep 1;n=$((n+1));done
[ -f /lib/firmware/dps.bin ] || { echo KEXEC_DPS_SETUP_FAIL;poweroff -f; }
insmod /publish.ko || { echo KEXEC_DPS_SETUP_FAIL;poweroff -f; }
echo KEXEC_EXEC_BEGIN
kexec -e
echo KEXEC_DPS_SETUP_FAIL
poweroff -f
