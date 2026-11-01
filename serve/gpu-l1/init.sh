#!/bin/sh
export PATH=/bin LD_LIBRARY_PATH=/usr/lib
mount -t proc proc /proc
mount -t sysfs sysfs /sys
mount -t devtmpfs devtmpfs /dev
for arg in $(cat /proc/cmdline); do
 case "$arg" in l1_omit_control=*) export L1_OMIT_CONTROL=${arg#*=} ;; esac
done
echo L1_REFERENCE_BOOT userspace=1 initramfs=1
insmod /drm.ko
insmod /nvidia.ko NVreg_DynamicPowerManagement=0x00
insmod /nvidia-uvm.ko
mknod /dev/nvidiactl c 195 255
mknod /dev/nvidia0 c 195 0
major=$(awk '$2=="nvidia-uvm" {print $1}' /proc/devices)
if [ -n "$major" ]; then mknod /dev/nvidia-uvm c "$major" 0; fi
if [ -c /dev/vport0p1 ]; then
 L1_TRACE_DEVICE=/dev/vport0p1 LD_PRELOAD=/recorder.so /persistent-reference
 echo L1_REFERENCE_EXIT=$?
else
 echo L1_TRACE_PORT_MISSING
fi
sleep 1
echo L1_REFERENCE_FINISHED
poweroff -f
