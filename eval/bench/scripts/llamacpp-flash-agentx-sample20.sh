#!/usr/bin/env bash
set -euo pipefail
# llama.cpp serving Qwen3.8-Flash-Next for the AgentX scenes, beside Strata
# (docs/osdi/experiments.md RQ4: KTransformers and llama.cpp beside Strata for
# Flash). The same IQ3_S GGUF Strata reads from the same pack disk; the model
# card says these GGUFs run unmodified in llama.cpp. Its own serving recipe for
# a MoE larger than VRAM: every layer on the GPU except the routed experts
# (--cpu-moe), one slot for independent requests or eight session slots in a shared KV pool, int8 KV (q8_0 with flash
# attention) as Strata's --kv int8, at the model's trained context, 262,144
# tokens. llama-server owns :8000 and speaks the same /v1/chat/completions the
# load client replays AgentX against.
ulimit -c 0
JOB_DIR=${MODELOS_SCENE_JOB:-$(cd -- "$(dirname -- "$0")" && pwd)}
OUT="$JOB_DIR/llamacpp"
mkdir -p "$OUT"
export HOME=/tmp/baseline-home TMPDIR=/tmp
mkdir -p "$HOME"
MODEL_DISK=$(python3 - "$JOB_DIR/inputs.json" <<'CONFIG'
import json,sys
cfg=json.load(open(sys.argv[1]))['perf']
print(cfg['data_disks'][0]['mount'])
CONFIG
)
LLAMA=/workspaces/modelos/assets/llama.cpp/llama.cpp-1.0.0/build/bin
exec "$LLAMA/llama-server" \
  -m "$MODEL_DISK/gguf/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf" \
  --alias ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF \
  -c 262144 -np "${MODELOS_LLAMA_SLOTS:-1}" --kv-unified -ngl auto --fit on --cpu-moe \
  -fa on -ctk q8_0 -ctv q8_0 \
  --jinja --temp 0 --ignore-eos --no-context-shift \
  -t "$(nproc)" \
  --host 0.0.0.0 --port 8000 --api-key modelos-local-benchmark \
  > "$OUT/server.log" 2>&1
