#!/bin/sh
export PATH=/bin LD_LIBRARY_PATH=/usr/lib
mount -t proc proc /proc
mount -t sysfs sysfs /sys
mount -t devtmpfs devtmpfs /dev
for x in netfs 9pnet 9pnet_virtio 9p;do insmod /$x.ko || poweroff -f;done
mount -t 9p -o trans=virtio,version=9p2000.L,msize=512000,cache=loose,ro reference /sysroot || poweroff -f
mount -t 9p -o trans=virtio,version=9p2000.L,msize=512000,cache=loose,ro workspace /sysroot/workspaces || poweroff -f
mkdir -p /lib/firmware
mount --bind /sysroot/lib/firmware /lib/firmware
mount --rbind /dev /sysroot/dev
mount --bind /proc /sysroot/proc
mount --bind /sys /sysroot/sys
mount -t tmpfs tmpfs /sysroot/tmp
insmod /sysroot/drm.ko
insmod /sysroot/nvidia.ko NVreg_DynamicPowerManagement=0x00 || poweroff -f
insmod /sysroot/nvidia-uvm.ko || poweroff -f
mknod /dev/nvidiactl c 195 255
mknod /dev/nvidia0 c 195 0
major=$(awk '$2=="nvidia-uvm"{print $1}' /proc/devices)
mknod /dev/nvidia-uvm c "$major" 0
for arg in $(cat /proc/cmdline);do case "$arg" in
 l1_reference_workload=*) export L1_REFERENCE_WORKLOAD=${arg#*=};;
 l1_reference_cubin=*) export L1_REFERENCE_CUBIN=${arg#*=};;
 l1_reference_extended=1) export L1_REFERENCE_EXTENDED=1;;
 l1_reference_no_record=1) export L1_NO_RECORD=1;;
 l1_reference_tile=*) export L1_PREFILL_TILE=${arg#*=};;
 l1_reference_grid_multiplier=*) export L1_REFERENCE_GRID_MULTIPLIER=${arg#*=};;
 l1_reference_block=*) export L1_REFERENCE_BLOCK=${arg#*=};;
 l1_reference_batch=1) export L1_BATCH_PREFILL=1;;
esac;done
if [ "${L1_NO_RECORD:-0}" = 1 ];then
 chroot /sysroot /launch-reference
 status=$?
else
 chroot /sysroot /bin/sh -c 'L1_TRACE_DEVICE=/dev/vport0p1 L1_TRACE_DELTA=1 LD_PRELOAD=/recorder.so /launch-reference'
status=$?
fi
status=${status:-$?}
echo L1_REFERENCE_EXIT=$status
poweroff -f
