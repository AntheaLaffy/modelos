#!/usr/bin/env bash
# CPU-only fixed-role profile; outputs and Linux sources remain outside the repo.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
source "$repo/serve/sources.env"
src=${LINUX_SRC:-/workspaces/trim/linux}
out=${ROLE_BUILD:-/workspaces/trim/build}
if ! git -C "$src" rev-parse --git-dir >/dev/null 2>&1; then
 git clone --no-checkout --single-branch --branch "$LINUX_BRANCH" "$LINUX_URL" "$src"
 git -C "$src" checkout --detach "$LINUX_COMMIT"
fi
if [ "$(git -C "$src" rev-parse HEAD)" != "$LINUX_COMMIT" ]; then
 echo "Select serve/sources.env Linux pin in a private source worktree: $LINUX_COMMIT" >&2;exit 1
fi
mkdir -p "$out"
cp "$repo/kernel/configs/modelos-role-cpu.config" "$out/.config"
make -C "$src" O="$out" LLVM=1 olddefconfig
make -C "$src" O="$out" LLVM=1 -j"${JOBS:-4}" bzImage
