#!/usr/bin/env bash
# CPU M2 transport comparison. Outputs never enter the source repository.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
src=$(realpath "${1:?Usage: build-fixture.sh PRIVATE_LINUX OUTPUT polled|linux}")
out=${2:?};mode=${3:?};mkdir -p "$out";out=$(realpath "$out")
case "$mode" in polled|linux);; *) exit 2;; esac
[[ "$src" != /workspaces/src/linux-serve && "$out" != "$src" ]]
source "$repo/serve/sources.env"
[[ $(git -C "$src" rev-parse HEAD) == "$LINUX_COMMIT" ]] || { echo 'Select serve/sources.env Linux pin first' >&2;exit 1; }
bash "$repo/serve/net/build.sh" "$out/stack"
python3 "$repo/serve/net/install-fixture.py" "$src" "$out" --stack "$out/stack/net-stack.o" --text-runtime "${MODELOS_TEXT_RUNTIME:-/workspaces/serve/text-build}"
cp "$repo/kernel/configs/modelos-trim-final.config" "$out/.config"
config=("$src/scripts/config" --file "$out/.config")
"${config[@]}" -e EFI -e EFI_STUB -e PRINTK_TIME -d WERROR --set-val NR_CPUS 8 -e MODELOS_NET_FIXTURE -d IPV6 -d INET_DIAG
if [[ "$mode" == polled ]];then
 "${config[@]}" -d NET -d VIRTIO_NET -e MODELOS_POLL_NET
else
 "${config[@]}" -d MODELOS_POLL_NET -e NET -e INET -e NETDEVICES -e NET_CORE -e VIRTIO_NET -e VIRTIO -e VIRTIO_MENU -e VIRTIO_PCI -d NET_SCHED
fi
make -C "$src" O="$out" LLVM=1 olddefconfig
make -C "$src" O="$out" LLVM=1 -j"${JOBS:-4}" bzImage vmlinux
