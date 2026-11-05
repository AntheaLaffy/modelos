#!/usr/bin/env bash
# Rebuild CPU code while sharing immutable captured GPU payload and page indices.
set -euo pipefail
root=$1;original=$2
repo=$(cd "$(dirname "$0")/../../.." && pwd)
cache=/workspaces/serve/generic-build-cache
exec 200>"$cache/build.lock"
flock 200
python3 - "$root" "$original" "$cache" <<'PY'
import shutil,sys
from pathlib import Path
root,original,cache=map(Path,sys.argv[1:]);root.mkdir(exist_ok=False)
for name in ['family.json','state-data.h','text-reference.json']:
 if(original/name).exists():shutil.copyfile(original/name,root/name)
for name,target in [('memory.bin',original/'memory.bin'),('capture',original/'capture'),('linux',cache/'linux'),('native',cache/'native')]:
 (root/name).symlink_to(target.resolve())
PY
if [ "${MODELOS_OWNER_HTTP:-0}" = 1 ] && [ -z "${MODELOS_NET_STACK:-}" ];then
 # Build this checkout's locked stack into the immutable runtime. Another
 # lane's mutable stack output may already speak a newer NIC ABI.
 bash "$repo/serve/net/build.sh" "$root/net"
 export MODELOS_NET_STACK="$root/net/net-stack.o"
fi
python3 "$repo/serve/gpu-l1/generic/install.py" "$root"
src=$(readlink -f "$root/linux");out=$(readlink -f "$root/native");nv=${MODELOS_NVIDIA_SOURCE:-/workspaces/src/nvidia-modelos}
# The serve build cache is protected by build.lock above. Scope an optional
# private RM source overlay to this build, leaving the shared vendor tree intact.
driver=$src/drivers/modelos-nvidia
previous_driver=$(readlink "$driver")
if [ "$(readlink -f "$driver")" != "$(readlink -f "$nv/kernel-open")" ];then
 trap 'ln -sfn "$previous_driver" "$driver"' EXIT
 ln -sfn "$nv/kernel-open" "$driver"
fi
flags=$(sh "$nv/kernel-open/conftest.sh" clang x86_64 "$src" "$out" build_cflags)
flags+=" -I$out/drivers/modelos-nvidia -I$nv/kernel-open"
"$src/scripts/config" --file "$out/.config" --set-val NR_CPUS 20
if [ "${MODELOS_OWNER_HTTP:-0}" = 1 ];then
 "$src/scripts/config" --file "$out/.config" -d NET -d VIRTIO_NET -d VIRTIO_PCI -e MODELOS_POLL_NET -e MODELOS_SERVE
else
 "$src/scripts/config" --file "$out/.config" -e NET -e INET -e IP_PNP -e NETDEVICES -e NET_CORE -e VIRTIO_MENU -e VIRTIO_PCI -e VIRTIO_NET -d IPV6 -d MODELOS_POLL_NET -e MODELOS_SERVE
fi
make -C "$src" O="$out" LLVM=1 olddefconfig
if [ "${MODELOS_OWNER_HTTP:-0}" != 1 ];then
 # Switching back from NET=n drops IP_PNP. A listener alone is insufficient:
 # this no-userspace control needs the frozen ip= command line at boot.
 for feature in NET INET IP_PNP VIRTIO_PCI VIRTIO_NET;do
  grep -qx "CONFIG_${feature}=y" "$out/.config" || { echo "Missing threaded TCP boot dependency: $feature" >&2;exit 1; }
 done
fi
make -C "$src" O="$out" LLVM=1 -j4 IGNORE_CC_MISMATCH=1 NV_CFLAGS_FROM_CONFTEST="$flags" bzImage vmlinux
cp "$out/arch/x86/boot/bzImage" "$root/bzImage"
cp "$out/.config" "$root/config"
