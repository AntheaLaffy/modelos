set -eu
# Capture the measured B128 shape using the stock SGLang server's graph path.
export MODELOS_SGLANG_DECODE_GRAPH_BATCH=128
exec /bin/sh /workspaces/repository/eval/bench/scripts/sglang-06b.sh
