#!/usr/bin/env bash
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
out=${1:?runtime output directory}
mkdir -p "$out"
export CARGO_TARGET_DIR="$out/target" RUSTC_BOOTSTRAP=1
export RUSTFLAGS='-Zunstable-options -Zplt=yes -Cforce-unwind-tables=no -Cpanic=immediate-abort -Crelocation-model=static -Ccode-model=kernel -Cno-redzone=yes -Cjump-tables=no -Cforce-frame-pointers=yes'
cargo build --release --target=x86_64-unknown-none -Zbuild-std=core --manifest-path="$src/Cargo.toml"
${LD_LLD:-/workspaces/serve/toolchain/usr/lib/llvm-19/bin/ld.lld} -r --gc-sections -u mos_role_high_ram_probe -u mos_role_dma_alloc -u mos_role_dma_free -u mos_role_enable_fpu -u mos_role_memory_add_ram -u mos_role_memory_import -u mos_role_memory_free_bytes -u mos_role_move_begin -u mos_role_move_finish "$out/target/x86_64-unknown-none/release/libmodelos_role_runtime.a" -o "$out/role-runtime.o"
