#!/usr/bin/env bash
set -euo pipefail
# Each backend has a short, private IPC namespace; ZMQ cannot create its parent.
mkdir -p "${VLLM_RPC_BASE_PATH:?}"
exec bash "$(dirname "$0")/vllm-shared-timeslice.sh" --enable-sleep-mode "$@"
