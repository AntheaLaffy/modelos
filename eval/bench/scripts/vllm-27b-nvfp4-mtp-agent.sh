#!/bin/sh
# The 27B on vLLM's documented MTP setting for the agent scenes, at the model's
# trained context, 262,144 tokens (max_position_embeddings): real coding-agent
# turns sit on 32K to 256K prefixes (TraceLab; method in docs/numbers.md).
# vLLM's parser takes the last value of a flag, so this overrides the base
# script's 8192.
exec bash "${MODELOS_REPOSITORY}/eval/bench/scripts/vllm-27b-nvfp4-mtp.sh" --max-model-len 262144 "$@"
