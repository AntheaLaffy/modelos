#!/bin/sh
export PATH=/bin LD_LIBRARY_PATH=/usr/lib
mount -t proc proc /proc
mount -t sysfs sysfs /sys
mount -t devtmpfs devtmpfs /dev
for path in /netfs.ko /9pnet.ko /9pnet_virtio.ko /9p.ko;do insmod "$path";done
mkdir /workspaces
mount -t 9p -o trans=virtio,version=9p2000.L,msize=512000,cache=loose,ro workspace /workspaces
insmod /drm.ko
insmod /nvidia.ko NVreg_DynamicPowerManagement=0x00
insmod /nvidia-uvm.ko
mknod /dev/nvidiactl c 195 255
mknod /dev/nvidia0 c 195 0
major=$(awk '$2=="nvidia-uvm"{print $1}' /proc/devices)
mknod /dev/nvidia-uvm c "$major" 0
for arg in $(cat /proc/cmdline);do case "$arg" in l1_reference_workload=*) export L1_REFERENCE_WORKLOAD=${arg#*=};;esac;done
L1_TRACE_DEVICE=/dev/vport0p1 L1_TRACE_DELTA=1 LD_PRELOAD=/recorder.so /launch-reference
echo L1_REFERENCE_EXIT=$?
sleep 1
poweroff -f
