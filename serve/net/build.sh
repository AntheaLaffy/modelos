#!/usr/bin/env bash
# Freestanding kernel archive; all generated output is lane-private.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
repo=$(git -C "$src" rev-parse --show-toplevel)
source "$repo/tools/paths.sh"
out=${1:?Usage: build.sh OUTPUT}
mkdir -p "$out"; out=$(realpath "$out")
export CARGO_TARGET_DIR="$out/target"
export RUSTC_BOOTSTRAP=1
export RUSTFLAGS='-Zunstable-options -Zplt=yes -Cforce-unwind-tables=no -Cpanic=immediate-abort -Crelocation-model=static -Ccode-model=kernel -Cno-redzone=yes -Cjump-tables=no -Cforce-frame-pointers=yes'
manifest=$(python3 "$repo/tools/runtime.py" --manifest modelos-net)
cargo build --locked --release --target=x86_64-unknown-none -Zbuild-std=core --manifest-path="$manifest"
provided=()
for input in "${@:2}"; do provided+=(--provided-by "$input"); done
python3 "$repo/tools/runtime.py" \
  --nm "$(mos_path toolchain)/usr/lib/llvm-19/bin/llvm-nm" \
  --linker "${LD_LLD:-$(mos_path toolchain)/usr/lib/llvm-19/bin/ld.lld}" \
  "${provided[@]}" --output "$out/net-stack.o" \
  "$out/target/x86_64-unknown-none/release/libmodelos_net.a"
