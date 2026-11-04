#!/usr/bin/env bash
# CPU-only production-library build. Generated code and caches stay on the PVC.
set -euo pipefail
source_dir=$(cd "$(dirname "$0")" && pwd)
out=${1:-/workspaces/serve/text-build}
case "$out" in /workspaces/*) ;; *) echo 'Build output must stay under /workspaces' >&2;exit 2;;esac
export TMPDIR=/workspaces/serve/tmp CARGO_HOME=/workspaces/serve/cargo-home
mkdir -p "$out" "$TMPDIR"
export CARGO_TARGET_DIR="$out/wasm" RUSTC_BOOTSTRAP=1
export RUSTFLAGS='--cfg getrandom_backend="custom"'
cargo build --locked --release --target wasm32-unknown-unknown -Zbuild-std=std,panic_abort --manifest-path "$source_dir/Cargo.toml"
toolchain=/workspaces/serve/toolchain
test "$("$toolchain/usr/bin/wasm2c" --version)" = 1.0.36
# Debian's WABT package omits these two runtime includes. Use the matching
# upstream release, preserving its copyright/license headers, in the output.
for helper in wasm-rt-impl-tableops.inc wasm-rt-mem-impl-helper.inc;do
 if [ ! -f "$toolchain/usr/share/wabt/wasm2c/$helper" ] && [ ! -f "$out/$helper" ];then
  curl -fLsS --retry 2 "https://raw.githubusercontent.com/WebAssembly/wabt/1.0.36/wasm2c/$helper" -o "$out/$helper"
 fi
done
"$toolchain/usr/bin/wasm2c" "$out/wasm/wasm32-unknown-unknown/release/modelos_production_text.wasm" --module-name mos_text -o "$out/tokenizer.c"
# C99 removes native TLS from WABT's single-owner runtime. Explicit bounds
# checks replace signal handlers/guard-page faults; no FS/GS base is changed.
flags=(-std=c99 -O2 -DNDEBUG -D_POSIX_C_SOURCE=200809L -DWASM_RT_USE_MMAP=0 -DWASM_RT_MEMCHECK_BOUNDS_CHECK=1 -DWASM_RT_STACK_DEPTH_COUNT=1 -DWASM_RT_ALLOW_SEGUE=0 -mno-red-zone -msse4.1 -fPIC -Wframe-larger-than=4096 -I"$out" -I"$toolchain/usr/include" -I"$toolchain/usr/share/wabt/wasm2c")
cc=${CC:-$toolchain/usr/bin/clang-19}
"$cc" "${flags[@]}" -c "$out/tokenizer.c" -o "$out/tokenizer.o"
"$cc" "${flags[@]}" -c "$toolchain/usr/share/wabt/wasm2c/wasm-rt-impl.c" -o "$out/wasm-rt.o"
"$cc" "${flags[@]}" -c "$toolchain/usr/share/wabt/wasm2c/wasm-rt-mem-impl.c" -o "$out/wasm-memory.o"
"$cc" "${flags[@]}" -I"$source_dir" -c "$source_dir/bridge.c" -o "$out/bridge.o"
"$cc" -shared "$out/tokenizer.o" "$out/wasm-rt.o" "$out/wasm-memory.o" "$out/bridge.o" -lm -o "$out/libmodelos-text.so"
