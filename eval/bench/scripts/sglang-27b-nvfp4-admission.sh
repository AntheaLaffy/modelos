#!/usr/bin/env bash
set -euo pipefail
# SGLang's own startup diagnostic requests enough hybrid-state slots.
# AgentX NEXTN uses5slots/request; auto-sizing selected1 even at0.92/8
# (bench-agentx-27b-sglang-mtp-sample20-1795857563862253206).
# Five is the exact minimum for one request, not a searched best setting.
# SGLang retains its own admission cap; this does not assert a256Krequest fits.
exec bash "${MODELOS_REPOSITORY}/eval/bench/scripts/sglang-27b-nvfp4.sh" \
  --mem-fraction-static 0.92 --max-running-requests 8 --max-mamba-cache-size 5 "$@"
