#!/bin/sh
# Full Linux only: prepare or receive a matched kernel handoff.
export PATH=/bin:/sbin:/usr/bin:/usr/sbin
mount -t proc proc /proc
mount -t sysfs sysfs /sys
mount -t devtmpfs devtmpfs /dev
mkdir -p /payload /handoff /sys/kernel/debug
request=restore:8;corrupt=0;receiver=0;target=modelos
for arg in $(cat /proc/cmdline); do
 case "$arg" in kexec_request=*) request=${arg#kexec_request=};; kexec_request_corrupt=1) corrupt=1;; kexec_resume_receiver=1) receiver=1;; kexec_target=linux) target=linux;; esac
done
insmod /nvidia.ko NVreg_DynamicPowerManagement=0x00 modelos_keep_gpu=0 || { echo KEXEC_NVIDIA_LOAD_FAIL; poweroff -f; }
insmod /nvidia-uvm.ko
mknod /dev/nvidiactl c 195 255
mknod /dev/nvidia0 c 195 0
major=$(awk '$2=="nvidia-uvm" {print $1}' /proc/devices)
[ -z "$major" ] || mknod /dev/nvidia-uvm c "$major" 0
if [ "$receiver" = 1 ]; then
 echo KEXEC_LINUX_RECEIVER_BEGIN
 insmod /linux-region.ko || { echo KEXEC_LINUX_REGION_FAIL; poweroff -f; }
 /linux-request
 result=$?
 echo KEXEC_LINUX_READY status=$result
 while :; do sleep 1; done
fi
mount -t ext4 -o ro /dev/vda /payload || { echo KEXEC_PAYLOAD_DISK_FAIL; poweroff -f; }
mount -t ext4 -o ro /dev/vdb /handoff || { echo KEXEC_HANDOFF_DISK_FAIL; poweroff -f; }
action=${request%%:*};emitted=${request#*:}
insmod /producer.ko mode=1 || { echo KEXEC_PRODUCER_PAYLOAD_FAIL; poweroff -f; }
mount -t debugfs debugfs /sys/kernel/debug
echo 1 > /sys/kernel/debug/kho/out/finalize
append="console=ttyS0 earlyprintk=serial,ttyS0,115200 keep_bootcon printk.time=1 kho=on reserve_mem=1280M:2M:modelos-image reserve_mem=64M:2M:modelos-request efi=noruntime panic=-1 nokaslr"
if [ "$target" = linux ]; then
 kexec -s -l /handoff/stock --initrd=/handoff/linux-init.cpio.gz --append="$append kho_scratch=256M kexec_resume_receiver=1" || { echo KEXEC_LOAD_FAIL; poweroff -f; }
else
 kexec -s -l /payload/target --append="$append modelos_request=$action" || { echo KEXEC_LOAD_FAIL; poweroff -f; }
fi
echo KEXEC_REQUEST_IMAGE_PRELOADED target=$target
/request-reference /payload/weights.bin /payload/qwen.cubin /lib/firmware/request.state "$emitted" || { echo KEXEC_PRODUCER_COMPUTE_FAIL; poweroff -f; }
insmod /request-producer.ko corrupt=$corrupt || { echo KEXEC_PRODUCER_PAYLOAD_FAIL; poweroff -f; }
echo KEXEC_EXEC_BEGIN
kexec -e
echo KEXEC_EXEC_FAIL
poweroff -f
