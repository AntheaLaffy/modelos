set -eu
# Qwen3.5-27B model card MTP recipe; unchanged stock launcher and checkpoint.
# https://huggingface.co/Qwen/Qwen3.5-27B#deployment
exec bash "${MODELOS_REPOSITORY}/eval/bench/scripts/vllm-27b-nvfp4.sh" --speculative-config '{"method":"mtp","num_speculative_tokens":2}' "$@"
