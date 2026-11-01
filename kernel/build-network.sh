#!/usr/bin/env bash
set -euo pipefail
# Build the fork's existing CPU token service without modifying its source.
# No serve-owned file, host service, GPU, initrd or installed kernel is changed.
repo=$(cd "$(dirname "$0")/.." && pwd)
src=${LINUX_SRC:-/workspaces/src/linux}
out=${BUILD_ROOT:-/workspaces/build}/${1:-modelos-network}
source "$repo/kernel/sources.env"
test "$(git -C "$src" rev-parse HEAD)" = "$LINUX_COMMIT"
cd "$src"
# The public pin contains the serve owner's application; never rewrite it.
git diff --quiet HEAD -- init/Kconfig init/Makefile init/modelos.c init/modelos_serve
git ls-files --error-unmatch init/modelos_serve/Makefile init/modelos_serve/qwen.h init/modelos_serve/qwen_fp.c init/modelos_serve/serve_core.c >/dev/null
grep -q '^config MODELOS_SERVE$' init/Kconfig
mkdir -p "$out"
export PATH=/usr/bin:$PATH
make O="$out" CC=gcc LD=ld modelos_cpu_defconfig
scripts/config --file "$out/.config" --enable PCI --enable NET --enable INET \
 --enable NETDEVICES --enable NET_CORE --enable VIRTIO_MENU --enable VIRTIO --enable VIRTIO_PCI \
 --enable VIRTIO_NET --enable IP_PNP --enable MODELOS_SERVE \
 --disable INTEL_MEI --disable VGA_ARB --disable INET_DIAG --disable NET_RX_BUSY_POLL --disable VIRTIO_PCI_LEGACY \
 --disable MODELOS_RUST --disable IPV6 --disable NETFILTER --disable UNIX \
 --disable PACKET --disable XFRM --disable IP_PNP_DHCP --disable IP_PNP_BOOTP --disable IP_PNP_RARP
make O="$out" CC=gcc LD=ld olddefconfig
for opt in MODELOS_SERVE PCI VIRTIO_NET INET IP_PNP; do grep -qx "CONFIG_$opt=y" "$out/.config"; done
set +e
make O="$out" CC=gcc LD=ld -j4 bzImage vmlinux
rc=$?
set -e
printf 'NETWORK_BUILD_EXIT=%s\n' "$rc"
if [ "$rc" = 0 ]; then
 python3 "$repo/kernel/audit-entry.py" "$out/vmlinux" >"$out/entry-audit.json"
 python3 - "$src" "$out" "$repo" <<'META'
import hashlib,json,subprocess,sys
from pathlib import Path
src,out,repo=map(Path,sys.argv[1:])
hashfile=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
data={'linux_commit':subprocess.check_output(['git','-C',str(src),'rev-parse','HEAD'],text=True).strip(),
      'working_diff_sha256':hashlib.sha256(subprocess.check_output(['git','-C',str(src),'diff','HEAD','--'])).hexdigest(),
      'application_sha256':{f:hashfile(src/'init/modelos_serve'/f) for f in ['qwen.h','qwen_fp.c','serve_core.c','Makefile']},
      'build_script_sha256':hashfile(repo/'kernel/build-network.sh')}
(out/'source.json').write_text(json.dumps(data,indent=2)+'\n')
META
 # Record the existing application inputs and selected compilation units.
 BUILD_ROOT="$(dirname "$out")" python3 "$repo/kernel/measure.py" "$(basename "$out")" --preprocess >"$out/measure.json"
fi
exit "$rc"
