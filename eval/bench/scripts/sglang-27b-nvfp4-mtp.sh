set -eu
# Qwen3.5-27B model card MTP recipe; unchanged stock launcher and checkpoint.
# https://huggingface.co/Qwen/Qwen3.5-27B#deployment
exec bash "${MODELOS_REPOSITORY}/eval/bench/scripts/sglang-27b-nvfp4-admission.sh" --speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 "$@"
