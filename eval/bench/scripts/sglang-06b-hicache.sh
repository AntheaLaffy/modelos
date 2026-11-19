set -eu
# Original SGLang HiCache host tier; sizing follows the installed worker's
# memory-aware defaults. No storage backend or additional disk is selected.
# https://docs.sglang.io/docs/advanced_features/hicache_best_practices
exec /bin/sh /workspaces/repository/eval/bench/scripts/sglang-06b.sh \
  --enable-hierarchical-cache --page-size 64 --enable-cache-report
