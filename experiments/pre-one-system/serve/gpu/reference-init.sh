#!/bin/sh
export PATH=/bin LD_LIBRARY_PATH=/usr/lib
mount -t proc proc /proc
mount -t sysfs sysfs /sys
mount -t devtmpfs devtmpfs /dev
echo REFERENCE_BOOT stock_linux=1 userspace=1 initramfs=1
insmod /drm.ko
echo REFERENCE_INSMOD_DRM status=$?
insmod /nvidia.ko NVreg_DynamicPowerManagement=0x00
status=$?
echo REFERENCE_INSMOD_NVIDIA status=$status
if [ "$status" = 0 ]; then
 insmod /nvidia-uvm.ko
 echo REFERENCE_INSMOD_UVM status=$?
 mknod /dev/nvidiactl c 195 255
 mknod /dev/nvidia0 c 195 0
 major=$(awk '$2=="nvidia-uvm" {print $1}' /proc/devices)
 if [ -n "$major" ]; then mknod /dev/nvidia-uvm c "$major" 0; fi
 /reference
 status=$?
 echo REFERENCE_EXEC_EXIT=$status
fi
echo REFERENCE_FINISHED
poweroff -f
