#!/usr/bin/env bash
# Build the public kernel-only TCP/Qwen application; never patch the trim tree.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
source "$repo/serve/sources.env"
src=/workspaces/src/linux-serve
out=/workspaces/build/serve/kernel
jobs=${JOBS:-4}
case "$jobs" in [1-8]) ;; *) echo 'JOBS must be 1..8' >&2; exit 2 ;; esac
mkdir -p "$out" /workspaces/logs/serve
if [ ! -d "$src/.git" ]; then
    if git -C /workspaces/src/linux cat-file -e "$LINUX_COMMIT^{commit}" 2>/dev/null; then
        git clone --quiet --local --no-hardlinks --no-checkout /workspaces/src/linux "$src"
    else
        git clone --no-checkout --depth 1 --branch "$LINUX_BRANCH" "$LINUX_URL" "$src"
    fi
    if ! git -C "$src" cat-file -e "$LINUX_COMMIT^{commit}" 2>/dev/null; then
        git -C "$src" fetch --depth 1 "$LINUX_URL" "$LINUX_COMMIT"
    fi
    git -C "$src" checkout --detach "$LINUX_COMMIT"
fi
test "$(git -C "$src" rev-parse HEAD)" = "$LINUX_COMMIT"
git -C "$src" diff --quiet HEAD --
# The pinned public fork contains the application and the kernel-only net adapter.
for file in qwen.h qwen_fp.c serve_core.c; do
    cmp "$repo/serve/$file" "$src/init/modelos_serve/$file"
done
cmp "$repo/serve/Makefile.kernel" "$src/init/modelos_serve/Makefile"
cp "$repo/serve/kernel.config" "$out/.config"
make -C "$src" O="$out" LLVM=1 olddefconfig
make -C "$src" O="$out" LLVM=1 -j"$jobs" bzImage vmlinux
python3 "$repo/kernel/audit-entry.py" "$out/vmlinux"
"$src/scripts/diffconfig" "$repo/kernel/configs/modelos-trim-cpu.config" "$out/.config" > /workspaces/logs/serve/network-config-diff.txt
stat -c '%n %s bytes' "$out/arch/x86/boot/bzImage" "$out/vmlinux"