#!/bin/sh
# The 27B on SGLang's documented MTP setting for the agent scenes (four
# closed-loop clients). Beside MTP, 128 running requests' hybrid state
# caches do not fit on 32 GB: "Not enough GPU memory for hybrid
# (mamba/linear-attention) state cache ... Try: (1) reduce
# --max-running-requests" (bench-agent-swesmith-27b-sglang-mtp-1795335622418530535).
exec bash /workspaces/repository/eval/bench/scripts/sglang-27b-nvfp4-mtp.sh --max-running-requests 16 "$@"
