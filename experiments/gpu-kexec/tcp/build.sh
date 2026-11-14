#!/bin/bash
set -euo pipefail
repo=$(cd "$(dirname "$0")/../../.."&&pwd)
base=/workspaces/kexec;work=$base/tcp;src=$base/linux-modelos
cmp "$repo/experiments/gpu-kexec/tcp/request.h" "$src/include/linux/modelos_kexec_tcp_request.h"
mkdir -p "$work/root" "$work/module" "$work/target" "$work/linux-root/bin"
for mode in modelos linux;do
 out=$base/build-tcp-$mode;mkdir -p "$out"
 config=$base/build-continuation/.config
 [ "$mode" != linux ] || config=$base/build-stock-buddy/.config
 cp "$config" "$out/.config"
 (cd "$src";scripts/kconfig/merge_config.sh -m -O "$out" "$out/.config" "$repo/experiments/gpu-kexec/tcp/network.config";make O="$out" LOCALVERSION= olddefconfig;make O="$out" LOCALVERSION= -j4 bzImage)
 cp "$out/arch/x86/boot/bzImage" "$work/target/$mode"
done
for name in publish.c request.h;do cp "$repo/experiments/gpu-kexec/tcp/$name" "$work/module/";done
for name in handoff.h cases.h;do cp "$repo/experiments/gpu-kexec/dps/$name" "$work/module/";done
cp "$repo/experiments/gpu-kexec/buddy/snapshot.h" "$work/module/"
echo 'obj-m += publish.o' > "$work/module/Makefile"
make -C "$base/linux-stock" O="$base/build-stock" M="$work/module" -j4 modules
cp -a "$base/dps/root/." "$work/root/"
cp "$work/module/publish.ko" "$work/root/"
gcc -O2 -Wall -Wextra -DREQUEST_LAYOUT_TAG=1 -I"$repo/experiments/gpu-kexec/dps" -I"$base/pinned-l1-inputs/serve" -I"$src/init/modelos_l1" -I"$base/repro-headers" "$repo/experiments/gpu-kexec/tcp/producer.c" -ldl -o "$work/root/dps-producer"
python3 - "$repo" "$work" <<'PY'
from pathlib import Path
import subprocess,sys
r,w=map(Path,sys.argv[1:]);s=subprocess.check_output(['git','-C',str(r),'show','8e7adb2:serve/gpu-kexec/dps/init.sh'],text=True)
s=s.replace('mode=tma','mode=tma\nreceiver=modelos')
s=s.replace('dps_copy=*)mode=${arg#dps_copy=};;','dps_copy=*)mode=${arg#dps_copy=};; receiver=*)receiver=${arg#receiver=};;')
a="kexec -s -l /handoff/target --append='console=ttyS0 earlyprintk=serial,ttyS0,115200 keep_bootcon printk.time=1 kho=on reserve_mem=1M:2M:modelos-dps efi=noruntime panic=-1 nokaslr'"
assert s.count(a)==1
s=s.replace(a,"""initrd_arg=
[ "$receiver" != linux ] || initrd_arg=--initrd=/handoff/linux.cpio.gz
kexec -s -l /handoff/$receiver $initrd_arg --append='console=ttyS0 earlyprintk=serial,ttyS0,115200 keep_bootcon printk.time=1 kho=on reserve_mem=1M:2M:modelos-dps reserve_mem=2M:2M:modelos-free modelos_reclaim_buddy efi=noruntime panic=-1 nokaslr ip=10.0.2.15::10.0.2.2:255.255.255.0:modelos:eth0:off'""")
s=s.replace('/dps-producer /payload/weights.bin', '/bin/busybox ifconfig eth0 10.0.2.15 netmask 255.255.255.0 up\n/dps-producer /payload/weights.bin')
s=s.replace('"$mode" /lib/firmware/dps.bin &','"$mode" /lib/firmware/dps.bin 32 0 &')
s=s.replace('"$n" -lt 180','"$n" -lt 18000').replace('do sleep 1;','do /bin/busybox sleep 0.01;')
(w/'root/init').write_text(s)
PY
chmod +x "$work/root/init";test ! -e "$work/root/lib/firmware/dps.bin"
(cd "$work/root";find . -print0|cpio --null -o -H newc 2>/dev/null|gzip -1) > "$work/init.cpio.gz"
cp "$work/root/bin/busybox" "$work/linux-root/bin/"
mkdir -p "$work/linux-root/dev"
test -e "$work/linux-root/dev/console" || mknod -m 600 "$work/linux-root/dev/console" c 5 1
test -e "$work/linux-root/dev/null" || mknod -m 666 "$work/linux-root/dev/null" c 1 3
printf '#!/bin/busybox sh\n/bin/busybox echo KEXEC_TCP_LINUX_INIT\nwhile :;do /bin/busybox sleep 3600;done\n' > "$work/linux-root/init";chmod +x "$work/linux-root/init"
(cd "$work/linux-root";find . -print0|cpio --null -o -H newc 2>/dev/null|gzip -1) > "$work/target/linux.cpio.gz"
truncate -s 64M "$work/target.ext4";mkfs.ext4 -q -F -d "$work/target" "$work/target.ext4"
# This image contains the identical qualified cubin/weights from the prior step.
test -e "$work/data.ext4" || ln "$base/continuation/data.ext4" "$work/data.ext4"
sha256sum "$work/init.cpio.gz" "$work/target.ext4" "$work/target/modelos" "$work/target/linux" > "$work/SHA256SUMS"
