#!/usr/bin/env bash
# The text component from these sources: the host library callers load, and the
# role image's object. Both are the same Rust crate; no C wrapper stands between
# it and either one.
set -euo pipefail
source_dir=$(cd "$(dirname "$0")" && pwd)
# All compiled output belongs to the Workspace's sole build directory.
# This standalone helper owns the same two build leases as tools/build.py.
if (($#)); then
    echo "text/build.sh takes no output directory; use the canonical build" >&2
    exit 2
fi
build_dir=/workspaces/core/mtp-build
out="$build_dir/text"
mkdir -p "$build_dir"
exec 8>"$build_dir.lock"
flock -x 8
exec 9>"$build_dir/.build.lock"
flock -x 9
mkdir -p "$out"
export CARGO_TARGET_DIR="$build_dir/cargo"
export TMPDIR="$build_dir/tmp"
mkdir -p "$TMPDIR"
export RUSTC_BOOTSTRAP=1

# The host library. Its `#[no_mangle]` entries are the component's whole API
# (`mos_text_*`); a caller loads it with dlopen and nothing else.
cargo build --locked --release \
    --manifest-path "$source_dir/Cargo.toml"
install -m 755 "$CARGO_TARGET_DIR/release/libmodelos_production_text.so" \
    "$out/libmodelos-text.so"

# The role image's object: the same crate, built the way the role runtime is
# (`kernel/role`) - a staticlib on the host target with `panicking = abort`,
# which is what the image links. No wasm, no C, no second implementation.
RUSTFLAGS='--cfg getrandom_backend="rdrand"' cargo rustc --locked --release \
    --manifest-path "$source_dir/Cargo.toml" --features freestanding --lib --crate-type staticlib
install -m 644 "$CARGO_TARGET_DIR/release/libmodelos_production_text.a" \
    "$out/text-aot.a"
echo "built $out/libmodelos-text.so and $out/text-aot.a"
