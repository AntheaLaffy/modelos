#!/bin/bash
# Pack our independent stock guest, then hold the shared GPU lock for its lifetime.
set -euo pipefail
root=/workspaces/l2/reference/root
repo=/workspaces/repository
run=${1:-run1}
[[ "$run" =~ ^[a-zA-Z0-9_-]+$ ]]
test ! -e /workspaces/traces/l2/"$run"/tape.bin
mkdir -p /workspaces/traces/l2/"$run" "$root/trace" "$root/l2modules"
cp /workspaces/l2/nvidia/kernel-open/nvidia.ko /workspaces/l2/nvidia/kernel-open/nvidia-uvm.ko "$root/"
list=/workspaces/l2/9p-init
: > "$list"
while read -r module; do
 name=$(basename "$module" .xz)
 xz -dc "$module" > "$root/l2modules/$name"
 echo "insmod /l2modules/$name" >> "$list"
done < <(for m in 9pnet_virtio 9p; do modprobe --show-depends --set-version=6.12.113+deb13-amd64 "$m"; done | awk '$1=="insmod"{print $2}' | awk '!seen[$0]++')
python3 - "$run" <<'PY'
from pathlib import Path
import sys
root=Path('/workspaces/l2/reference/root')
s=Path('/workspaces/l2/reference-init.sh').read_text()
s=s.replace('echo REFERENCE_BOOT',Path('/workspaces/l2/9p-init').read_text()+'\necho REFERENCE_BOOT')
s=s.replace('echo REFERENCE_FINISHED','''echo 1 > /proc/l2freeze
mount -t 9p -o trans=virtio,version=9p2000.L l2trace /trace
cat /proc/l2freeze > /trace/counters.txt
cat /proc/l2trace > /trace/tape.bin
echo L2_TRACE_SAVED
echo REFERENCE_FINISHED''')
(root/'init').write_text(s)
p=Path('/workspaces/l2/reference-run.py')
s=p.read_text().replace("Path('/workspaces/build/gpu-serve/reference')","Path('/workspaces/l2/reference')")
s=s.replace("Path('/workspaces/logs/gpu-serve')",f"Path('/workspaces/traces/l2/{sys.argv[1]}')")
s=s.replace("Path('/workspaces/repository/docs/gpu-serve')",f"Path('/workspaces/traces/l2/{sys.argv[1]}')")
s=s.replace("for name in DEVICES:args+=",f"args += ['-fsdev','local,id=l2,path=/workspaces/traces/l2/{sys.argv[1]},security_model=none','-device','virtio-9p-pci,fsdev=l2,mount_tag=l2trace']\nfor name in DEVICES:args+=")
Path('/workspaces/l2/run.py').write_text(s)
PY
(cd "$root" && find . -print0 | cpio --null -o -H newc 2>/dev/null | gzip -1) > /workspaces/l2/reference/init.cpio.gz
sha256sum /workspaces/l2/reference/init.cpio.gz /workspaces/l2/nvidia/kernel-open/nvidia.ko > /workspaces/l2/reference/SHA256SUMS
flock /workspaces/gpu.lock python3 /workspaces/l2/run.py
