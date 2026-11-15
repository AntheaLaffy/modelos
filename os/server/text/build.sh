#!/usr/bin/env bash
# The text component from these sources: the host library callers load, and the
# role image's object. Both are the same Rust crate; no C wrapper stands between
# it and either one.
set -euo pipefail
source_dir=$(cd "$(dirname "$0")" && pwd)
out=${1:-/var/tmp/modelos-text}
mkdir -p "$out"
out=$(cd "$out" && pwd)
export CARGO_HOME=${MODELOS_TEXT_CARGO_HOME:-${CARGO_HOME:-$out/cargo-home}}
mkdir -p "$out" "$CARGO_HOME"
export TMPDIR=${MODELOS_TEXT_TMPDIR:-$out/tmp}
mkdir -p "$TMPDIR"
export RUSTC_BOOTSTRAP=1

# The host library. Its `#[no_mangle]` entries are the component's whole API
# (`mos_text_*`); a caller loads it with dlopen and nothing else.
CARGO_TARGET_DIR="$out/host" cargo build --locked --release \
    --manifest-path "$source_dir/Cargo.toml"
install -m 755 "$out/host/release/libmodelos_production_text.so" \
    "$out/libmodelos-text.so"

# The role image's object: the same crate, built the way the role runtime is
# (`kernel/role`) - a staticlib on the host target with `panicking = abort`,
# which is what the image links. No wasm, no C, no second implementation.
CARGO_TARGET_DIR="$out/kernel" cargo rustc --locked --release \
    --manifest-path "$source_dir/Cargo.toml" --lib --crate-type staticlib
install -m 644 "$out/kernel/release/libmodelos_production_text.a" \
    "$out/text-aot.a"
echo "built $out/libmodelos-text.so and $out/text-aot.a"
