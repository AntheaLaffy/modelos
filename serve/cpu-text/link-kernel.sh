#!/usr/bin/env bash
# Link the unchanged AOT algorithm to the kernel's preallocated-memory adapter.
set -euo pipefail
source_dir=$(cd "$(dirname "$0")" && pwd)
out=${1:-/workspaces/serve/text-build}
component=${MODELOS_TEXT_SOURCE:-$source_dir}
cc=/workspaces/serve/toolchain/usr/bin/clang-19
flags=(-std=c99 -O2 -DNDEBUG -D_POSIX_C_SOURCE=200809L -DWASM_RT_USE_MMAP=0 -DWASM_RT_MEMCHECK_BOUNDS_CHECK=1 -DWASM_RT_STACK_DEPTH_COUNT=1 -DWASM_RT_ALLOW_SEGUE=0 -mno-red-zone -fPIC -I"$out" -I/workspaces/serve/toolchain/usr/include)
if [ ! -f "$out/tokenizer-kernel.o" ] || [ "$out/tokenizer.c" -nt "$out/tokenizer-kernel.o" ];then
 "$cc" "${flags[@]}" -fno-pic -mcmodel=kernel -fno-jump-tables -fno-omit-frame-pointer -c "$out/tokenizer.c" -o "$out/tokenizer-kernel.o"
fi
# Kernel callers use an 8-byte stack ABI. Realign at the native-C boundary
# before entering the production AOT algorithm, which uses SSE and 16 bytes.
"$cc" "${flags[@]}" -fno-pic -mcmodel=kernel -mstackrealign -fno-optimize-sibling-calls -fno-omit-frame-pointer -I"$source_dir" -c "$source_dir/bridge.c" -o "$out/bridge-kernel.o"
"$cc" "${flags[@]}" -c "$source_dir/kernel-runtime.c" -o "$out/kernel-runtime.o"
"$cc" "${flags[@]}" -mno-sse -mno-sse2 -mno-mmx -msoft-float -c "$component/http-service.c" -o "$out/http-kernel.o"
/workspaces/serve/toolchain/usr/lib/llvm-19/bin/ld.lld -r "$out/tokenizer-kernel.o" "$out/bridge-kernel.o" "$out/kernel-runtime.o" "$out/http-kernel.o" -o "$out/text-aot.o"
