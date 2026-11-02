#!/bin/sh
export PATH=/bin LD_LIBRARY_PATH=/usr/lib
mount -t proc proc /proc
mount -t sysfs sysfs /sys
mount -t devtmpfs devtmpfs /dev
mkdir -p /handoff /payload /sys/kernel/debug
mount -t ext4 -o ro /dev/vdb /handoff || { echo KEXEC_LIVE_SETUP_FAIL; poweroff -f; }
gpu=0;keep=0;corrupt=0;probe=0
for arg in $(cat /proc/cmdline);do
 case "$arg" in live_gpu=1)gpu=1;;live_keep=1)keep=1;;live_corrupt=1)corrupt=1;;live_probe=1)probe=1;;esac
done
mount -t debugfs debugfs /sys/kernel/debug
echo 1 > /sys/kernel/debug/kho/out/finalize
kexec -s -l /handoff/target --append='console=ttyS0 earlyprintk=serial,ttyS0,115200 keep_bootcon printk.time=1 kho=on reserve_mem=1M:2M:modelos-live efi=noruntime panic=-1 nokaslr' || { echo KEXEC_LIVE_SETUP_FAIL;poweroff -f; }
if [ "$gpu" = 1 ];then
 mount -t ext4 -o ro /dev/vda /payload || { echo KEXEC_LIVE_SETUP_FAIL; poweroff -f; }
 insmod /nvidia.ko NVreg_DynamicPowerManagement=0x00 modelos_keep_gpu=$keep || { echo KEXEC_LIVE_SETUP_FAIL; poweroff -f; }
 insmod /nvidia-uvm.ko || { echo KEXEC_LIVE_SETUP_FAIL; poweroff -f; }
 mknod /dev/nvidiactl c 195 255;mknod /dev/nvidia0 c 195 0
 major=$(awk '$2=="nvidia-uvm" {print $1}' /proc/devices)
 [ -z "$major" ] || mknod /dev/nvidia-uvm c "$major" 0
 /resident-prepare /payload/weights.bin /payload/qwen.cubin /lib/firmware/resident.bin &
 n=0
 while [ ! -f /lib/firmware/resident.bin ] && [ "$n" -lt 180 ];do sleep 1;n=$((n+1));done
 [ -f /lib/firmware/resident.bin ] || { echo KEXEC_LIVE_SETUP_FAIL;poweroff -f; }
fi
insmod /resident-publish.ko gpu=$gpu corrupt=$corrupt probe=$probe || { echo KEXEC_LIVE_SETUP_FAIL;poweroff -f; }
echo KEXEC_EXEC_BEGIN
kexec -e
echo KEXEC_LIVE_SETUP_FAIL
poweroff -f
