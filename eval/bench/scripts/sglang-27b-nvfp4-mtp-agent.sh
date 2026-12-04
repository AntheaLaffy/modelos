#!/bin/sh
# The 27B on SGLang's documented MTP setting for the agent scenes (four
# closed-loop clients). SGLang loads the MTP draft with its own embedding
# and head (5.53 GB beside the target's 20.14 GB), so at the base script's
# 0.85 static fraction 0.37 GB is left and 128 requests' hybrid state
# caches do not fit: "Not enough GPU memory for hybrid
# (mamba/linear-attention) state cache ... Try: (1) reduce
# --max-running-requests, (2) increase --mem-fraction-static"
# (bench-agent-swesmith-27b-sglang-mtp-1795336082039741057). Both, as it
# says: 8 running requests, 0.92 static. The context is the model's trained
# 262,144 tokens (max_position_embeddings), as real coding-agent turns sit on
# 32K to 256K prefixes (TraceLab; docs/numbers.md); the last flag wins.
exec bash "${MODELOS_REPOSITORY}/eval/bench/scripts/sglang-27b-nvfp4-mtp.sh" --mem-fraction-static 0.92 --max-running-requests 8 --context-length 262144 "$@"
