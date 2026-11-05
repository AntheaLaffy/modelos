#!/usr/bin/env bash
set -euo pipefail
source_dir=$(cd "$(dirname "$0")" && pwd)
output=${1:-/workspaces/serve/loadgen/loadgen}
case "$output" in /workspaces/*) ;; *) exit 2 ;; esac
mkdir -p "$(dirname "$output")"
json_prefix=${JSON_C_PREFIX:-/workspaces/serve/loadgen-tools/root/usr}
# Link the production JSON implementation statically; libcurl owns HTTP/SSE
# transport parsing. Neither dependency is a reimplementation of an engine.
c++ -std=c++17 -O3 -DNDEBUG -Wall -Wextra -pthread -I"$json_prefix/include" \
 "$source_dir/main.cc" "$json_prefix/lib/x86_64-linux-gnu/libjson-c.a" -lcurl -o "$output"
