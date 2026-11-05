#!/usr/bin/env bash
# Build a pinned Linux tree outside the repository; never install on the host.
set -euo pipefail
profile=${1:-baseline}
src=${LINUX_SRC:-/workspaces/src/linux}
out=${BUILD_ROOT:-/workspaces/build}/$profile
repo=$(cd "$(dirname "$0")/.." && pwd)
source "$repo/kernel/sources.env"
if [ ! -d "$src/.git" ]; then
    mkdir -p "$(dirname "$src")"
    git clone --no-checkout --depth 1 --branch "$LINUX_BRANCH" "$LINUX_URL" "$src"
    git -C "$src" fetch --depth 1 "$LINUX_URL" "$LINUX_COMMIT"
    git -C "$src" checkout --detach "$LINUX_COMMIT"
fi
if [ "$(git -C "$src" rev-parse HEAD)" != "$LINUX_COMMIT" ]; then
    echo "Linux HEAD differs from kernel/sources.env; preserve edits and select $LINUX_COMMIT explicitly." >&2
    exit 1
fi
if ! git -C "$src" diff --quiet HEAD --; then
    echo "Building local tracked Linux edits on pinned HEAD (development build)." >&2
fi
if [[ "$profile" == *-rust ]] || [[ "$profile" == modelos-trim* ]]; then export LLVM=1; export PATH="/usr/bin:$PATH"; fi
mkdir -p "$out"
if [ -f "$repo/kernel/configs/$profile.config" ]; then
    cmp -s "$repo/kernel/configs/$profile.config" "$out/.config" || cp "$repo/kernel/configs/$profile.config" "$out/.config"
elif [ "$profile" = baseline ]; then
    make -C "$src" O="$out" x86_64_defconfig
else
    echo "No configuration for $profile" >&2; exit 1
fi
make -C "$src" O="$out" olddefconfig
if grep -qx CONFIG_MODELOS_NVIDIA=y "$out/.config"; then
    "$repo/kernel/nvidia-prepare.sh"
fi
make -C "$src" O="$out" -j"${JOBS:-4}" bzImage vmlinux
stat -c '%n %s bytes' "$out/arch/x86/boot/bzImage" "$out/vmlinux"
size "$out/vmlinux"
