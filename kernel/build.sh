#!/usr/bin/env bash
# Build a pinned Linux tree outside the repository; never install on the host.
set -euo pipefail
profile=${1:-baseline}
src=${LINUX_SRC:-/workspaces/src/linux}
out=${BUILD_ROOT:-/workspaces/build}/$profile
repo=$(cd "$(dirname "$0")/.." && pwd)
if [ ! -d "$src/.git" ]; then
    mkdir -p "$(dirname "$src")"
    git clone --depth 1 --branch v6.18.57 https://git.kernel.org/pub/scm/linux/kernel/git/stable/linux.git "$src"
fi
test "$(git -C "$src" rev-parse HEAD)" = 2ff600d29ee478d0a8d46ef8a58afb5e038fe692
if [ "$profile" = modelos-rust ]; then export LLVM=1; fi
mkdir -p "$out"
if [ -f "$repo/kernel/configs/$profile.config" ]; then
    cp "$repo/kernel/configs/$profile.config" "$out/.config"
elif [ "$profile" = baseline ]; then
    make -C "$src" O="$out" x86_64_defconfig
else
    echo "No configuration for $profile" >&2; exit 1
fi
if grep -qx CONFIG_MODELOS=y "$out/.config"; then
    for patch in "$repo"/kernel/patches/*.patch; do
        if ! git -C "$src" apply --reverse --check "$patch" 2>/dev/null; then
            git -C "$src" apply --check "$patch"
            git -C "$src" apply "$patch"
        fi
    done
fi
make -C "$src" O="$out" olddefconfig
make -C "$src" O="$out" -j"${JOBS:-4}" bzImage vmlinux
stat -c '%n %s bytes' "$out/arch/x86/boot/bzImage" "$out/vmlinux"
size "$out/vmlinux"
