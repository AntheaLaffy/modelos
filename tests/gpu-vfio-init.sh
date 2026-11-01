#!/bin/sh
export PATH=/bin
mount -t proc proc /proc
mount -t sysfs sysfs /sys
mount -t devtmpfs devtmpfs /dev
for device in /sys/bus/pci/devices/*; do
    read vendor < "$device/vendor"
    read product < "$device/device"
    read class < "$device/class"
    echo "TEST_GUEST_PCI $vendor $product $class"
done
echo TEST_GUEST_ENUM_DONE
poweroff -f
