#!/usr/bin/env bash
set -euo pipefail
# Strata 0.1.45.3 serving Qwen3.8-Flash-Next, under the development lane's capture
# hook: this script installs the hook itself (MODELOS_KERNEL_CAPTURE,
# MODELOS_CAPTURE_TIMELINE, LD_PRELOAD), so the engine's kernel launches,
# copies, stream syncs and host steps land in $JOB/kernel-capture.
#
# The engine itself serves no HTTP: serve.server owns :8000 and spawns the
# engine with the production argv from the lifecycle scenes
# (bench/experiments/lifecycle-baselines), so that wrapper is what runs here.
ulimit -c 0
JOB_DIR=$(cd -- "$(dirname -- "$0")" && pwd)
OUT="$JOB_DIR/strata"
mkdir -p "$OUT" "$JOB_DIR/kernel-capture"
export HOME=/tmp/baseline-home TMPDIR=/tmp
mkdir -p "$HOME"

# The raw pack arrives as the scene's data disk, at its mount root.
MODEL_DISK=$(python3 - "$JOB_DIR/inputs.json" <<'CONFIG'
import json,sys
cfg=json.load(open(sys.argv[1]))['perf']
print(cfg['data_disks'][0]['mount'])
CONFIG
)
BUNDLE=/workspaces/modelos/assets/offload-original-worker-r2
ENGINE="$BUNDLE/state/image/opt/strata/components/engine/0.1.45.3-linux-x86_64-cuda-cuda13/strata"

python3 - "$OUT/server.json" "$MODEL_DISK" "$ENGINE" "$BUNDLE" <<'CONFIG'
import json, sys
path, model_disk, engine, bundle = sys.argv[1:5]
json.dump(dict(
    exe=engine,
    args=[
        "--pack", model_disk + "/pack",
        "--native", model_disk + "/gguf/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf",
        "--expert-profile", bundle + "/state/source/data/expert-profile.bin",
        "--expert-cache", "auto", "--prefill", "512", "--spec", "6", "--spec-min-p", "0.7",
        "--mtp", model_disk + "/mtp/rt", "--max-context", "8192", "--kv", "int8",
        "--ple-gguf", model_disk + "/gguf/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf",
        "--batch", "4", "--batch-max-context", "8192", "--batch-mtp",
        "--no-low-ram", "--resident-experts", "--eos-ids", "2147483647",
    ],
    cwd=path.rsplit("/", 1)[0], log=path.rsplit("/", 1)[0] + "/engine.log",
    tokenizer=model_disk + "/pack/tokenizer",
    model_name="ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF",
    arch=None, api_key="modelos-local-benchmark",
    sampling=dict(temperature=0, presence_penalty=0, frequency_penalty=0, repetition_penalty=1),
    env=dict(
        LD_LIBRARY_PATH=engine.rsplit("/", 1)[0] + ":/usr/lib",
        STRATA_OFFLINE="1", STRATA_SLOT_COPY_DIRECT="1", STRATA_SLOT_COPY_BATCHSYNC="1",
        STRATA_SLOT_CKPT_MOVE="1", STRATA_QSA_SLOTS="1", STRATA_ROUTE_TAIL_SKIP="0",
        STRATA_RESIDENT_HEADROOM_GIB="3"),
), open(path, "w"), indent=1)
CONFIG

# The hook is only preloaded by the vLLM wrapper's own script, so a scene whose
# baseline is this file must install it here: the same library, the same
# timeline switch, the same output directory.
CAPTURE_LIB=$(python3 - "$JOB_DIR/inputs.json" <<'CONFIG'
import json,sys
print(json.load(open(sys.argv[1]))['perf']['timeline_capture']['library'])
CONFIG
)
export MODELOS_KERNEL_CAPTURE="$JOB_DIR/kernel-capture"
export MODELOS_CAPTURE_TIMELINE=1
export LD_PRELOAD="$CAPTURE_LIB"

export PYTHONPATH="$BUNDLE/state/source:$BUNDLE/state/source/tools"
export STRATA_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
exec /workspaces/venvs/perf-sglang/bin/python -m serve.server \
  --engine strata --config "$OUT/server.json" --host 0.0.0.0 --port 8000
