#!/bin/sh
# Full-Linux comparison: tiny bootstrap, same receiver on a read-only block root.
export PATH=/bin
mount -t devtmpfs devtmpfs /dev
mount -t ext4 -o ro /dev/vdb /root || { echo KEXEC_DISKROOT_MOUNT_FAIL; poweroff -f; }
echo KEXEC_DISKROOT_SWITCH
exec switch_root /root /init
