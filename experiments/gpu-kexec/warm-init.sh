#!/bin/sh
export PATH=/bin LD_LIBRARY_PATH=/usr/lib
mount -t proc proc /proc
mount -t sysfs sysfs /sys
mount -t devtmpfs devtmpfs /dev
mkdir -p /payload /sys/kernel/debug
mount -t ext4 -o ro /dev/vda /payload || { echo KEXEC_PAYLOAD_DISK_FAIL; poweroff -f; }
keep=0
request=;corrupt=0
for arg in $(cat /proc/cmdline); do
 case "$arg" in kexec_request=*) request=${arg#kexec_request=};; kexec_request_corrupt=1) corrupt=1;; esac
done
case "$(cat /proc/cmdline)" in *kexec_keep_gpu=1*) keep=1;; esac
insmod /nvidia.ko NVreg_DynamicPowerManagement=0x00 modelos_keep_gpu=$keep || { echo KEXEC_NVIDIA_LOAD_FAIL; poweroff -f; }
insmod /nvidia-uvm.ko
mkdir -p /tmp
mknod /dev/nvidiactl c 195 255
mknod /dev/nvidia0 c 195 0
major=$(awk '$2=="nvidia-uvm" {print $1}' /proc/devices)
[ -z "$major" ] || mknod /dev/nvidia-uvm c "$major" 0
if [ -n "$request" ]; then
 action=${request%%:*};emitted=${request#*:}
 [ "$keep" = 0 ] || { echo KEXEC_PRODUCER_COMPUTE_FAIL; poweroff -f; }
 # Model image and both named ranges exist before the request starts.
 insmod /producer.ko mode=1 || { echo KEXEC_PRODUCER_PAYLOAD_FAIL; poweroff -f; }
 mount -t debugfs debugfs /sys/kernel/debug
 echo 1 > /sys/kernel/debug/kho/out/finalize
 kexec -s -l /payload/target --append="console=ttyS0 earlyprintk=serial,ttyS0,115200 keep_bootcon printk.time=1 kho=on reserve_mem=1280M:2M:modelos-image reserve_mem=64M:2M:modelos-request modelos_request=$action efi=noruntime panic=-1 nokaslr" || { echo KEXEC_LOAD_FAIL; poweroff -f; }
 echo KEXEC_REQUEST_IMAGE_PRELOADED
 /request-reference /payload/weights.bin /payload/qwen.cubin /lib/firmware/request.state "$emitted" || { echo KEXEC_PRODUCER_COMPUTE_FAIL; poweroff -f; }
 insmod /request-producer.ko corrupt=$corrupt || { echo KEXEC_PRODUCER_PAYLOAD_FAIL; poweroff -f; }
 echo KEXEC_EXEC_BEGIN
 kexec -e
 echo KEXEC_EXEC_FAIL
 poweroff -f
fi
if [ "$keep" = 1 ]; then
 KEXEC_KEEP_CONTEXT=1 LD_PRELOAD=/state.so /reference &
 n=0
 while [ ! -f /tmp/context-ready ] && [ "$n" -lt 120 ]; do sleep 1; n=$((n+1)); done
 [ -f /tmp/context-ready ] || { echo KEXEC_PRODUCER_COMPUTE_FAIL; poweroff -f; }
else
 LD_PRELOAD=/state.so /reference || { echo KEXEC_PRODUCER_COMPUTE_FAIL; poweroff -f; }
fi
old=$(cat /tmp/old-state 2>/dev/null)
[ "$keep" = 0 ] || [ -f /tmp/old-state ] || { echo KEXEC_OLD_STATE_MISSING; poweroff -f; }
mode=$((keep+1))
insmod /producer.ko $old mode=$mode || { echo KEXEC_PRODUCER_PAYLOAD_FAIL; poweroff -f; }
mount -t debugfs debugfs /sys/kernel/debug
echo 1 > /sys/kernel/debug/kho/out/finalize
kexec -s -l /payload/target --append='console=ttyS0 earlyprintk=serial,ttyS0,115200 keep_bootcon printk.time=1 kho=on reserve_mem=1280M:2M:modelos-image efi=noruntime panic=-1 nokaslr' || { echo KEXEC_LOAD_FAIL; poweroff -f; }
echo KEXEC_EXEC_BEGIN
kexec -e
echo KEXEC_EXEC_FAIL
poweroff -f
