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
if [[ "$profile" == *-rust ]] || [[ "$profile" == modelos-trim* ]]; then export LLVM=1; export PATH="/usr/bin:$PATH"; fi
mkdir -p "$out"
if [ -f "$repo/kernel/configs/$profile.config" ]; then
    cmp -s "$repo/kernel/configs/$profile.config" "$out/.config" || cp "$repo/kernel/configs/$profile.config" "$out/.config"
elif [ "$profile" = baseline ]; then
    make -C "$src" O="$out" x86_64_defconfig
else
    echo "No configuration for $profile" >&2; exit 1
fi
if grep -qx CONFIG_MODELOS=y "$out/.config"; then
    patch_index=$(mktemp "$src/.modelos-index.XXXXXX")
    trap 'rm -f "$patch_index" "$patch_index.lock"' EXIT
    GIT_INDEX_FILE="$patch_index" git -C "$src" read-tree HEAD
    patch_paths=()
    for patch in "$repo"/kernel/patches/[0-9][0-9][0-9][0-9]-*.patch; do
        GIT_INDEX_FILE="$patch_index" git -C "$src" apply --cached "$patch"
        while IFS=$'\t' read -r added deleted path; do
            patch_paths+=("$path")
        done < <(git -C "$src" apply --numstat "$patch")
    done
    if ! GIT_INDEX_FILE="$patch_index" git -C "$src" diff --quiet -- "${patch_paths[@]}"; then
        for patch in "$repo"/kernel/patches/[0-9][0-9][0-9][0-9]-*.patch; do
            if ! git -C "$src" apply --reverse --check "$patch" 2>/dev/null; then
                git -C "$src" apply --check "$patch"
                git -C "$src" apply "$patch"
            fi
        done
        GIT_INDEX_FILE="$patch_index" git -C "$src" diff --quiet -- "${patch_paths[@]}"
    fi
    rm -f "$patch_index"
    trap - EXIT
fi
make -C "$src" O="$out" olddefconfig
if grep -qx CONFIG_MODELOS_NVIDIA=y "$out/.config"; then
    "$repo/kernel/nvidia-prepare.sh"
fi
make -C "$src" O="$out" -j"${JOBS:-4}" bzImage vmlinux
stat -c '%n %s bytes' "$out/arch/x86/boot/bzImage" "$out/vmlinux"
size "$out/vmlinux"
