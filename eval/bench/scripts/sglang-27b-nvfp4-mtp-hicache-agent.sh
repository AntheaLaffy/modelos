#!/usr/bin/env bash
set -euo pipefail
# The original 27B AgentX deployment, trained context 262144 and NEXTN MTP.
# HiCache uses SGLang's memory-aware host-tier sizing and hybrid-state cache;
# no disk backend or artificial GPU pool limit is introduced.
# https://docs.sglang.io/docs/advanced_features/hicache_best_practices
# HiCache packs target and NEXTN draft rows together, so both KV dtypes
# must match. Target auto already resolves this ModelOpt checkpoint to FP8;
# draft auto resolved BF16 (job1795863016426955209). Pin both to documented
# fp8_e4m3; keep compute BF16, original weights, MTP and full context.
# https://docs.sglang.io/docs/advanced_features/server_arguments
exec bash /workspaces/repository/eval/bench/scripts/sglang-27b-nvfp4-mtp-agent.sh \
  --enable-hierarchical-cache --page-size 64 --enable-cache-report \
  --kv-cache-dtype fp8_e4m3 --speculative-draft-kv-cache-dtype fp8_e4m3 "$@"
