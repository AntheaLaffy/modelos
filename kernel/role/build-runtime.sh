#!/usr/bin/env bash
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
out=${1:?runtime output directory}
repo=$(git -C "$src" rev-parse --show-toplevel)
source "$repo/tools/paths.sh"
toolchain=$(mos_path toolchain)
mkdir -p "$out"
export CARGO_TARGET_DIR="$out/target" RUSTC_BOOTSTRAP=1
export RUSTFLAGS='-Zunstable-options -Zplt=yes -Cforce-unwind-tables=no -Cpanic=immediate-abort -Crelocation-model=static -Ccode-model=kernel -Cno-redzone=yes -Cjump-tables=no -Cforce-frame-pointers=yes'
manifest=$(python3 "$repo/tools/runtime.py" --manifest modelos-role-runtime)
cargo build --release --target=x86_64-unknown-none -Zbuild-std=core --manifest-path="$manifest"
# Components already linked elsewhere keep sole ownership of shared ABI.
provided=()
for input in "${@:2}"; do provided+=(--provided-by "$input"); done
python3 "$repo/tools/runtime.py" \
  --nm "$toolchain/usr/lib/llvm-19/bin/llvm-nm" \
  --linker "${LD_LLD:-$toolchain/usr/lib/llvm-19/bin/ld.lld}" \
  "${provided[@]}" --output "$out/role-runtime.o" \
  "$out/target/x86_64-unknown-none/release/libmodelos_role_runtime.a"
# Rust implementation symbols are private to this partial link. In particular,
# independently linked core/net archives may retain the same compiler-builtins
# helper. Keep the default-visibility C ABI global without exporting helpers.
${LLVM_OBJCOPY:-$toolchain/usr/bin/llvm-objcopy-19} --localize-hidden "$out/role-runtime.o"
