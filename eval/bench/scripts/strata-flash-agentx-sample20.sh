#!/usr/bin/env bash
set -euo pipefail
# Strata 0.1.45.3 serving Qwen3.8-Flash-Next for the AgentX scenes (quote 431):
# its serve defaults as the agent baseline runs them (eval/strata/bench.py in
# agent mode: one slot, --prefill auto, --spec 6, int8 KV, the route tail skip
# its own decision) at the model's trained context, 262,144 tokens. serve.server
# owns :8000 and spawns the engine; the load client replays AgentX against it as
# it does every engine, so the gaps, subagent fan-outs and job metrics match.
ulimit -c 0
JOB_DIR=${MODELOS_SCENE_JOB:-$(cd -- "$(dirname -- "$0")" && pwd)}
OUT="$JOB_DIR/strata"
mkdir -p "$OUT"
export HOME=/tmp/baseline-home TMPDIR=/tmp
mkdir -p "$HOME"
MODEL_DISK=$(python3 - "$JOB_DIR/inputs.json" <<'CONFIG'
import json,sys
cfg=json.load(open(sys.argv[1]))['perf']
print(cfg['data_disks'][0]['mount'])
CONFIG
)
BUNDLE=/local-nvme/assets/offload-original-worker-r2
ENGINE="$BUNDLE/state/image/opt/strata/components/engine/0.1.45.3-linux-x86_64-cuda-cuda13/strata"
python3 - "$OUT/server.json" "$MODEL_DISK" "$ENGINE" "$BUNDLE" <<'CONFIG'
import json, os, sys
path, model_disk, engine, bundle = sys.argv[1:5]
json.dump(dict(
    exe=engine,
    args=[
        "--pack", model_disk + "/pack",
        "--native", model_disk + "/gguf/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf",
        "--expert-profile", bundle + "/state/source/data/expert-profile.bin",
        "--expert-cache", "auto", "--prefill", "auto", "--spec", "6", "--spec-min-p", "0.7",
        "--mtp", model_disk + "/mtp/rt", "--max-context", "262144", "--kv", "int8",
        "--ple-gguf", model_disk + "/gguf/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf",
        "--eos-ids", "2147483647",
    ],
    cwd=path.rsplit("/", 1)[0], log=path.rsplit("/", 1)[0] + "/engine.log",
    tokenizer=model_disk + "/pack/tokenizer",
    model_name="ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF",
    arch=None, api_key="modelos-local-benchmark",
    sampling=dict(temperature=0, presence_penalty=0, frequency_penalty=0, repetition_penalty=1),
    env=dict(
        LD_LIBRARY_PATH=engine.rsplit("/", 1)[0] + ":/usr/lib:" + os.environ.get('LD_LIBRARY_PATH', ''),
        STRATA_OFFLINE="1", STRATA_SLOT_COPY_DIRECT="1", STRATA_SLOT_COPY_BATCHSYNC="1",
        STRATA_SLOT_CKPT_MOVE="1", STRATA_QSA_SLOTS="1"),
), open(path, "w"), indent=1)
CONFIG
export PYTHONPATH="$BUNDLE/state/source:$BUNDLE/state/source/tools"
export STRATA_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
exec /workspaces/venvs/perf-sglang/bin/python -m serve.server \
  --engine strata --config "$OUT/server.json" --host 0.0.0.0 --port 8000
