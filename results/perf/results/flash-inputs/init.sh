#!/bin/sh
export PATH=/bin
mount -t proc proc /proc
mount -t sysfs sysfs /sys
mount -t devtmpfs devtmpfs /dev
for path in /netfs.ko /9pnet.ko /9pnet_virtio.ko /9p.ko; do
 insmod "$path" || { echo PERF_MODULE_FAIL; poweroff -f; }
done
mount -t 9p -o trans=virtio,version=9p2000.L,msize=512000,cache=loose,ro perfroot /sysroot || poweroff -f
mount -t 9p -o trans=virtio,version=9p2000.L,msize=512000,cache=loose workspace /sysroot/workspaces || poweroff -f
mkdir -p /dev/shm
mount -t tmpfs -o size=4G tmpfs /dev/shm
mount --rbind /dev /sysroot/dev
mount --bind /proc /sysroot/proc
mount --bind /sys /sysroot/sys
mount -t tmpfs tmpfs /sysroot/tmp
mkdir -p /sysroot/tmp/modelos-perf
mount -t 9p -o trans=virtio,version=9p2000.L,msize=512000,cache=loose perflocal /sysroot/tmp/modelos-perf || poweroff -f
mount -t tmpfs tmpfs /sysroot/run
insmod /virtio_blk.ko || { echo PERF_DISK_MODULE_FAIL; poweroff -f; }
insmod /crc32c-intel.ko || { echo PERF_DISK_MODULE_FAIL; poweroff -f; }
insmod /crc32c_generic.ko || { echo PERF_DISK_MODULE_FAIL; poweroff -f; }
insmod /jbd2.ko || { echo PERF_DISK_MODULE_FAIL; poweroff -f; }
insmod /mbcache.ko || { echo PERF_DISK_MODULE_FAIL; poweroff -f; }
insmod /crc16.ko || { echo PERF_DISK_MODULE_FAIL; poweroff -f; }
insmod /ext4.ko || { echo PERF_DISK_MODULE_FAIL; poweroff -f; }
mkdir -p /sysroot/tmp/offload
mount -t ext4 -o ro,noload /dev/vda /sysroot/tmp/offload || { echo PERF_DISK_MOUNT_FAIL; poweroff -f; }

ip link set lo up
insmod /drm.ko
insmod /nvidia.ko NVreg_DynamicPowerManagement=0x00 NVreg_RestrictProfilingToAdminUsers=0 || poweroff -f
insmod /nvidia-uvm.ko || poweroff -f
mknod /dev/nvidiactl c 195 255
mknod /dev/nvidia0 c 195 0
major=$(awk '$2=="nvidia-uvm" {print $1}' /proc/devices)
mknod /dev/nvidia-uvm c "$major" 0
echo PERF_DRIVER_READY
chroot /sysroot /bin/bash /workspaces/build/perf/job.sh
echo PERF_JOB_EXIT=$?
poweroff -f
