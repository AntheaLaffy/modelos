#!/usr/bin/env bash
# Production text algorithm and the role image's AOT object, from these sources.
set -euo pipefail
source_dir=$(cd "$(dirname "$0")" && pwd)
out=${1:-/var/tmp/modelos-text}
mkdir -p "$out"
out=$(cd "$out" && pwd)
export TMPDIR=${MODELOS_TEXT_TMPDIR:-$out/tmp}
export CARGO_HOME=${MODELOS_TEXT_CARGO_HOME:-${CARGO_HOME:-$out/cargo-home}}
mkdir -p "$out" "$TMPDIR"
export CARGO_TARGET_DIR="$out/wasm" RUSTC_BOOTSTRAP=1
export RUSTFLAGS='--cfg getrandom_backend="custom"'
repo=$(cd "$source_dir/../../.." && pwd)
source "$repo/tools/paths.sh"
cargo build --locked --release --target wasm32-unknown-unknown -Zbuild-std=std,panic_abort --manifest-path "$source_dir/Cargo.toml"
toolchain=${MODELOS_TEXT_TOOLCHAIN:-$(mos_path toolchain)}
test "$("$toolchain/usr/bin/wasm2c" --version)" = 1.0.36
# Debian's WABT package omits these two runtime includes. Use the matching
# upstream release, preserving its copyright/license headers, in the output.
for helper in wasm-rt-impl-tableops.inc wasm-rt-mem-impl-helper.inc;do
 if [ ! -f "$toolchain/usr/share/wabt/wasm2c/$helper" ] && [ ! -f "$out/$helper" ];then
  curl -fLsS --retry 2 "https://raw.githubusercontent.com/WebAssembly/wabt/1.0.36/wasm2c/$helper" -o "$out/$helper"
 fi
done
"$toolchain/usr/bin/wasm2c" "$out/wasm/wasm32-unknown-unknown/release/modelos_production_text.wasm" --module-name mos_text -o "$out/tokenizer.c"
# C99 removes native TLS. The wrapper keeps call depth with each instance;
# explicit bounds replace signal handlers/guard pages; no FS/GS base is changed.
flags=(-std=c99 -O2 -DNDEBUG -D_POSIX_C_SOURCE=200809L -DWASM_RT_USE_MMAP=0 -DWASM_RT_MEMCHECK_BOUNDS_CHECK=1 -DWASM_RT_STACK_DEPTH_COUNT=1 -DWASM_RT_ALLOW_SEGUE=0 -mno-red-zone -msse4.1 -fPIC -Wframe-larger-than=4096 -I"$out" -I"$toolchain/usr/include" -I"$toolchain/usr/share/wabt/wasm2c")
cc=${CC:-$toolchain/usr/bin/clang-19}
"$cc" "${flags[@]}" -I"$source_dir" -c "$source_dir/tokenizer-instance.c" -o "$out/tokenizer.o"
"$cc" "${flags[@]}" -c "$toolchain/usr/share/wabt/wasm2c/wasm-rt-impl.c" -o "$out/wasm-rt.o"
"$cc" "${flags[@]}" -c "$toolchain/usr/share/wabt/wasm2c/wasm-rt-mem-impl.c" -o "$out/wasm-memory.o"
"$cc" "${flags[@]}" -I"$source_dir" -c "$source_dir/bridge.c" -o "$out/bridge.o"
"$cc" -shared "$out/tokenizer.o" "$out/wasm-rt.o" "$out/wasm-memory.o" "$out/bridge.o" -lm -o "$out/libmodelos-text.so"
# The same generated algorithm, bound only to the role memory/entropy/clock
# ABI. The old blocking HTTP gateway is not part of the product object.
kernel_flags=(-fno-pic -mcmodel=kernel -fno-jump-tables -fno-omit-frame-pointer)
"$cc" "${flags[@]}" "${kernel_flags[@]}" -I"$source_dir" -c "$source_dir/tokenizer-instance.c" -o "$out/tokenizer-kernel.o"
"$cc" "${flags[@]}" "${kernel_flags[@]}" -mstackrealign -fno-optimize-sibling-calls -I"$source_dir" -c "$source_dir/bridge.c" -o "$out/bridge-kernel.o"
"$cc" "${flags[@]}" "${kernel_flags[@]}" -I"$source_dir" -c "$source_dir/kernel-runtime.c" -o "$out/kernel-runtime.o"
"$toolchain/usr/lib/llvm-19/bin/ld.lld" -r "$out/tokenizer-kernel.o" "$out/bridge-kernel.o" "$out/kernel-runtime.o" -o "$out/text-aot.o"
