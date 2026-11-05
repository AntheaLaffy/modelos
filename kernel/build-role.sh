#!/usr/bin/env bash
# CPU-only model-object and Op-role profile; outputs and Linux sources remain outside the repo.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
source "$repo/serve/sources.env"
src=${LINUX_SRC:-/workspaces/trim/linux}
out=${ROLE_BUILD:-/workspaces/trim/build}
if ! git -C "$src" rev-parse --git-dir >/dev/null 2>&1; then
 git clone --no-checkout --depth 1 --single-branch --branch "$LINUX_BRANCH" "$LINUX_URL" "$src"
 git -C "$src" fetch --depth 1 origin "$LINUX_COMMIT"
 git -C "$src" checkout --detach "$LINUX_COMMIT"
fi
if [ "$(git -C "$src" rev-parse HEAD)" != "$LINUX_COMMIT" ]; then
 echo "Select serve/sources.env Linux pin in a private source worktree: $LINUX_COMMIT" >&2;exit 1
fi
mkdir -p "$out"
cp "$repo/kernel/configs/modelos-role-cpu.config" "$out/.config"
python3 "$repo/kernel/role-image.py" --tokenizer "${ROLE_TOKENIZER:?Set ROLE_TOKENIZER to tokenizer.json}" --oracle "${ROLE_ORACLE:?Set ROLE_ORACLE to existing text-reference.json}" --out "$out/init/modelos_role"
cp "${ROLE_TEXT_RUNTIME:?Set ROLE_TEXT_RUNTIME to the frozen cpu-text runtime}/text-aot.o" "$out/init/modelos_role/text-aot.o"
bash "$repo/kernel/role/build-runtime.sh" "$out/role-runtime"
cp "$out/role-runtime/role-runtime.o" "$out/init/modelos_role/role-runtime.o"
bash "$repo/serve/net/build.sh" "$out/net-runtime"
cp "$out/net-runtime/net-stack.o" "$out/init/modelos_role/net-stack.o"
make -C "$src" O="$out" LLVM=1 olddefconfig
make -C "$src" O="$out" LLVM=1 MODELOS_TEXT_SOURCE="$repo/serve/cpu-text" MODELOS_CORE_SOURCE="$repo/serve/core" MODELOS_NET_SOURCE="$repo/serve/net" -j"${JOBS:-4}" bzImage
