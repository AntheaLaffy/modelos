#!/usr/bin/env bash
set -euo pipefail
# The original 27B AgentX deployment, trained context 262144 and NEXTN MTP.
# HiCache uses SGLang's memory-aware host-tier sizing and hybrid-state cache;
# no disk backend or artificial GPU pool limit is introduced.
# https://docs.sglang.io/docs/advanced_features/hicache_best_practices
exec bash /workspaces/repository/eval/bench/scripts/sglang-27b-nvfp4-mtp-agent.sh \
  --enable-hierarchical-cache --page-size 64 --enable-cache-report "$@"
