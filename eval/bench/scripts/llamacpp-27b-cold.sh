#!/usr/bin/env bash
set -euo pipefail
export MODELOS_LLAMA_SLOTS=1 MODELOS_LLAMA_CTX=4096
exec bash /workspaces/repository/eval/bench/scripts/llamacpp-27b.sh
