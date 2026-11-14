#!/bin/bash
set -euo pipefail
repo=$(cd "$(dirname "$0")/../../.."&&pwd)
base=/workspaces/kexec;work=$base/buddy;src=$base/linux-modelos;out=$base/build-buddy
cmp "$repo/experiments/gpu-kexec/buddy/snapshot.h" "$src/include/linux/kexec_free_snapshot.h"
mkdir -p "$out" "$work/root" "$work/module" "$work/target"
cp "$base/build-dps/.config" "$out/.config"
make -C "$src" O="$out" olddefconfig
make -C "$src" O="$out" -j4 bzImage
python3 - "$repo" "$work" <<'PY'
from pathlib import Path
import subprocess,sys
r,w=map(Path,sys.argv[1:])
pin='9df5feb5fc5fc26a0e490f25d6c93939818ade4f'
s=subprocess.check_output(['git','-C',str(r),'show',pin+':serve/gpu-kexec/dps/publish.c'],text=True)
s=s.replace('#include "handoff.h"','#include "handoff.h"\n#include "snapshot.h"')
a=' q=phys_to_virt(h->queue_phys);if(q[0]!=24||q[1]!=24||q[5])return -EINVAL;'
assert s.count(a)==1
s=s.replace(a,a+'''
 {
  phys_addr_t free_start,free_bytes;
  struct kexec_free_snapshot *snapshot;
  if(!reserve_mem_find_by_name(KEXEC_FREE_NAME,&free_start,&free_bytes)||free_bytes<sizeof(*snapshot))return -EINVAL;
  snapshot=phys_to_virt(free_start);
  WRITE_ONCE(snapshot->protected_phys,h->queue_phys);wmb();
 }
''')
(w/'module/publish.c').write_text(s)

PY
for name in handoff.h cases.h;do cp "$repo/experiments/gpu-kexec/dps/$name" "$work/module/";done
cp "$repo/experiments/gpu-kexec/buddy/snapshot.h" "$work/module/"
echo 'obj-m += publish.o' > "$work/module/Makefile"
make -C "$base/linux-stock" O="$base/build-stock" M="$work/module" -j4 modules
cp -a "$base/dps/root/." "$work/root/"
# Re-create the generated init after copying the immutable reference root.
python3 - "$work" "$repo" <<'PY'
from pathlib import Path
import subprocess,sys
w,r=map(Path,sys.argv[1:]);p=w/'root/init';s=subprocess.check_output(['git','-C',str(r),'show','9df5feb5fc5fc26a0e490f25d6c93939818ade4f:serve/gpu-kexec/dps/init.sh'],text=True)
a="kexec -s -l /handoff/target --append='console=ttyS0 earlyprintk=serial,ttyS0,115200 keep_bootcon printk.time=1 kho=on reserve_mem=1M:2M:modelos-dps efi=noruntime panic=-1 nokaslr'"
assert s.count(a)==1
s=s.replace(a,'''
target_args='console=ttyS0 earlyprintk=serial,ttyS0,115200 keep_bootcon printk.time=1 kho=on reserve_mem=1M:2M:modelos-dps reserve_mem=2M:2M:modelos-free efi=noruntime panic=-1 nokaslr modelos_buddy_arena'
case "$(cat /proc/cmdline)" in *kexec_reclaim=1*)target_args="$target_args modelos_reclaim_buddy";;esac
kexec -s -l /handoff/target --append="$target_args"'''.strip());p.write_text(s)
PY
cp "$work/module/publish.ko" "$work/root/";chmod +x "$work/root/init"
test ! -e "$work/root/lib/firmware/dps.bin"
(cd "$work/root";find . -print0|cpio --null -o -H newc 2>/dev/null|gzip -1) > "$work/init.cpio.gz"
test -e "$work/data.ext4" || ln "$base/dps/data.ext4" "$work/data.ext4"
cp "$out/arch/x86/boot/bzImage" "$work/target/target"
truncate -s 32M "$work/target.ext4";mkfs.ext4 -q -F -d "$work/target" "$work/target.ext4"
sha256sum "$work/init.cpio.gz" "$work/target.ext4" "$work/target/target" > "$work/SHA256SUMS"
