#!/usr/bin/env bash
# Freestanding kernel archive; all generated output is lane-private.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$src/../.." && pwd)
source "$repo/tools/paths.sh"
out=${1:?Usage: build.sh OUTPUT}
mkdir -p "$out"; out=$(realpath "$out")
export CARGO_TARGET_DIR="$out/target"
export RUSTC_BOOTSTRAP=1
export RUSTFLAGS='-Zunstable-options -Zplt=yes -Cforce-unwind-tables=no -Cpanic=immediate-abort -Crelocation-model=static -Ccode-model=kernel -Cno-redzone=yes -Cjump-tables=no -Cforce-frame-pointers=yes'
cargo build --locked --release --target=x86_64-unknown-none -Zbuild-std=core --manifest-path="$src/Cargo.toml"
${LD_LLD:-$(mos_path toolchain)/usr/lib/llvm-19/bin/ld.lld} -r --gc-sections -u mos_net_next_poll_ns -u mos_net_init -u mos_net_storage_bytes -u mos_net_poll -u mos_net_flush -u mos_net_accept -u mos_net_reclaim_idle -u mos_net_diagnostics -u mos_net_full_snapshots -u mos_net_read -u mos_net_write -u mos_net_close -u mos_net_abort "$out/target/x86_64-unknown-none/release/libmodelos_net.a" -o "$out/net-stack.o"
