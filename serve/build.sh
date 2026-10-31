#!/usr/bin/env bash
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
src=/workspaces/src/linux-serve
out=/workspaces/build/serve/kernel
base=3e2e2c4c10458ac6a3b202b3d225fbf6254dd5c6
jobs=${JOBS:-4}
case "$jobs" in [1-8]) ;; *) echo "JOBS must be 1..8" >&2; exit 2 ;; esac
mkdir -p "$out" /workspaces/logs/serve
if [ ! -d "$src/.git" ]; then
    git clone --no-hardlinks --branch v6.18.57 /workspaces/src/linux "$src"
fi
test "$(git -C "$src" rev-parse HEAD)" = 2ff600d29ee478d0a8d46ef8a58afb5e038fe692
patches=()
for name in 0001-modelos-kernel-only-entry.patch 0002-modelos-rust-entry.patch; do
    path=/workspaces/logs/serve/$name
    git -C "$repo" show "$base:kernel/patches/$name" > "$path"
    patches+=("$path")
done
entry_patch=/workspaces/logs/serve/0003-delete-user-entry.patch
git -C "$repo" show 7bc9d72ff9eb74ddcacb459e12d7dc41050224a8:kernel/patches/0003-delete-user-entry.patch > "$entry_patch"
patches+=("$entry_patch")
patches+=("$repo/kernel/patches/serve-0001-kernel-token-service.patch")
patches+=("$repo/kernel/patches/serve-0002-remove-network-user-entry.patch")
index=$(mktemp "$src/.serve-index.XXXXXX")
trap 'rm -f "$index" "$index.lock"' EXIT
GIT_INDEX_FILE="$index" git -C "$src" read-tree HEAD
paths=()
for patch in "${patches[@]}"; do
    GIT_INDEX_FILE="$index" git -C "$src" apply --cached "$patch"
    while IFS=$'\t' read -r added deleted path; do paths+=("$path"); done < <(git -C "$src" apply --numstat "$patch")
done
if ! GIT_INDEX_FILE="$index" git -C "$src" diff --quiet -- "${paths[@]}"; then
    for patch in "${patches[@]}"; do
        if ! git -C "$src" apply --reverse --check "$patch" 2>/dev/null; then
            git -C "$src" apply --check "$patch"
            git -C "$src" apply "$patch"
        fi
    done
    GIT_INDEX_FILE="$index" git -C "$src" diff --quiet -- "${paths[@]}"
fi
rm -f "$index"
trap - EXIT
mkdir -p "$src/init/modelos_serve"
cp "$repo/serve/qwen.h" "$repo/serve/qwen_fp.c" "$repo/serve/serve_core.c" "$src/init/modelos_serve/"
cp "$repo/serve/Makefile.kernel" "$src/init/modelos_serve/Makefile"
if [ -f "$repo/serve/kernel.config" ]; then
    cp "$repo/serve/kernel.config" "$out/.config"
else
    git -C "$repo" show "$base:kernel/configs/modelos.config" > "$out/.config"
    "$src/scripts/config" --file "$out/.config" --enable NET --enable INET \
      --enable NETDEVICES --enable NET_CORE --enable VIRTIO_NET --enable IP_PNP \
      --enable MODELOS_SERVE --disable MODELOS_RUST --disable IPV6 --disable NETFILTER \
      --disable UNIX --disable PACKET --disable XFRM --disable IP_PNP_DHCP \
      --disable IP_PNP_BOOTP --disable IP_PNP_RARP
fi
"$src/scripts/config" --file "$out/.config" --enable MODELOS_KERNEL_ONLY \
    --enable LD_DEAD_CODE_DATA_ELIMINATION --disable X86_FRED --disable XEN \
    --disable IA32_EMULATION --disable X86_X32_ABI --disable X86_VSYSCALL_EMULATION
make -C "$src" O="$out" olddefconfig
make -C "$src" O="$out" -j"$jobs" bzImage vmlinux
cp "$out/.config" "$repo/serve/kernel.config"
git -C "$repo" show "$base:kernel/configs/modelos.config" > /workspaces/logs/serve/base.config
"$src/scripts/diffconfig" /workspaces/logs/serve/base.config "$out/.config" > /workspaces/logs/serve/network-config-diff.txt
stat -c '%n %s bytes' "$out/arch/x86/boot/bzImage" "$out/vmlinux"
