#!/usr/bin/env python3
"""RQ1 corpora and ModelOS scenes: W3 per-model arrivals over W2 requests (docs/osdi/experiments.md RQ1).

Models. Model i is the i-th entry of `lineup`: one 8B in four (i % 4 == 1), the rest
0.6B, alternating base and Qwen3Guard-Gen fine-tune within each size, over the four
distinct checkpoints `kernels/capture/image/inputs-rq1.json` carries. Past the first
use of a checkpoint a model is a private copy of it (its own weights and KV in the
guest), as the many-model scenes already run copies.

Arrivals (W3). Each model replays its own window of an LLM inference trace: even
models the Azure LLM inference 2023 conversation trace, odd models BurstGPT (the first
20,000 rows; `eval/traces/sources.json`). Model i takes the window that starts at row
(i // 2) * stride of its trace, eight windows a trace. The window's K = rate x duration
arrivals keep their recorded gaps, dilated uniformly so that the window, up to the
arrival after it, lasts `duration`: the model's mean rate is `rate`. The stream is
then rotated by a phase fixed per model (seeded), so models neither start together
nor share bursts.

Requests (W2). ShareGPT first user turns rendered as Qwen3 chat requests with the
recorded answer's length, with `eval/traces/sharegpt.py`'s filter and template, in the
Qwen3 tokenizer all four checkpoints share. Model i's k-th request is pool[i + 16 k],
so a model sends the same requests at every point of every sweep. W1 (AgentX) rows
are not used here: the 0.6B and 8B Images serve 8,192 tokens, and the AgentX turns
are tens of thousands (`--agentx` counts how many fit); they enter with the 27B and
Flash points.

SLO. Per model, the MLPerf server SLO of plan.md section 2 (TTFT 2 s, time a token
100 ms, the Llama-3.1-8B class, for every dense model up to 8B), times the point's
scale (1.0, 0.5, 0.3). The client also reports the fixed interactive (500 ms/30 ms)
and 100 ms tiers.

Points: (a) counts 2, 4, 6, 8, 12, 16 at 0.5 requests a second a model; (b) rates
0.125, 0.25, 1, 2, 4 at 8 models (0.5 is count 8); (c) scales 0.5 and 0.3 at 8 models
and 0.5 a second (1.0 is count 8). Each point is 600 s of arrivals.

    /workspaces/venvs/perf-sglang/bin/python eval/traces/rq1.py \\
        --corpora /workspaces/modelos/assets/rq1/corpora
"""
import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]
from tools.paths import paths  # noqa: E402

MAX_MODELS = 16
DURATION_S = 600.0
RATE = 0.5
COUNTS = (2, 4, 6, 8, 12, 16)
RATES = (0.125, 0.25, 1.0, 2.0, 4.0)
SCALES = (0.5, 0.3)
FIXED_COUNT = 8
SEED = 425
TOKENIZER = "/local-nvme/models/qwen3-0.6b/hf/tokenizer.json"
INPUTS = "kernels/capture/image/inputs-rq1.json"
# The four checkpoints in the input set's device order (1 = vda ... 4 = vdd).
IMAGES = {
    "Qwen3-0.6B": dict(device=1, key=1, source="Qwen/Qwen3-0.6B", hidden_size=1024),
    "Qwen3-8B": dict(device=2, key=3, source="Qwen/Qwen3-8B", hidden_size=4096),
    "Qwen3Guard-Gen-0.6B": dict(device=3, key=5, source="Qwen/Qwen3Guard-Gen-0.6B", hidden_size=1024),
    "Qwen3Guard-Gen-8B": dict(device=4, key=6, source="Qwen/Qwen3Guard-Gen-8B", hidden_size=4096),
}
SLO = dict(ttft_ms=2000, tpot_ms=100)
SLO_SOURCE = ("docs/osdi/plan.md section 2: MLPerf server SLO (TTFT <= 2 s, TPOT <= 100 ms; the "
              "Llama-3.1-8B class) for every dense model up to 8B; docs/osdi/experiments.md RQ1 (c) scales it")
TRACES = ("azure-conv", "burst")


def lineup(count):
    """(model_id, Image name) for the first `count` models."""
    rows, small, large = [], 0, 0
    for i in range(count):
        if i % 4 == 1:
            image = ("Qwen3-8B", "Qwen3Guard-Gen-8B")[large % 2]
            large += 1
        else:
            image = ("Qwen3-0.6B", "Qwen3Guard-Gen-0.6B")[small % 2]
            small += 1
        rows.append((f"rq1-m{i:02d}", image))
    return rows


def tag(value):
    text = f"{value:g}"
    return text.replace(".", "_")


def windows(stamps, index, rate):
    """Model `index`'s arrival offsets (seconds in [0, DURATION_S)) and their provenance."""
    trace = TRACES[index % 2]
    times = stamps[trace]
    stride = len(times) // (MAX_MODELS // 2)
    start = (index // 2) * stride
    count = round(rate * DURATION_S)
    if count < 1 or start + count >= len(times) or count >= stride:
        raise SystemExit(f"{trace} has no window of {count} arrivals at {start} (stride {stride})")
    span = times[start + count] - times[start]
    if span <= 0:
        raise SystemExit(f"{trace} window at {start} has no span")
    dilation = DURATION_S / span
    phase = random.Random(SEED * 1000 + index).random() * DURATION_S
    offsets = [((times[start + j] - times[start]) * dilation + phase) % DURATION_S for j in range(count)]
    return offsets, dict(trace=trace, start_row=start, arrivals=count, source_span_s=span,
                         dilation=dilation, phase_s=phase)


def pool_of(dataset, wanted):
    """The first `wanted` ShareGPT requests in Qwen3 chat form (sharegpt.py's 1x filter)."""
    from tokenizers import Tokenizer
    from sharegpt import HEAD, TAIL, conversations
    tok = Tokenizer.from_file(TOKENIZER)
    count = lambda s: len(tok.encode(s, add_special_tokens=False).ids)  # noqa: E731
    rows = []
    for index, item in conversations(dataset):
        turns = item.get("conversations") or []
        if len(turns) < 2 or turns[0].get("from") != "human" or turns[1].get("from") != "gpt":
            continue
        prompt, answer = turns[0].get("value"), turns[1].get("value")
        if not isinstance(prompt, str) or not isinstance(answer, str):
            continue
        n_prompt, n_out = count(prompt), count(answer)
        if n_prompt < 4 or n_out < 4 or n_prompt > 1024 or n_prompt + n_out > 2048:
            continue
        text = HEAD + prompt + TAIL
        rows.append(dict(text=text, input_tokens=count(text), output_tokens=n_out,
                         source_index=index, source_id=item.get("id")))
        if len(rows) == wanted:
            return rows
    raise SystemExit(f"ShareGPT holds {len(rows)} requests, {wanted} wanted")


def corpus(models, rate, stamps, pool):
    rows, provenance = [], []
    for index, (model_id, image) in enumerate(models):
        offsets, window = windows(stamps, index, rate)
        provenance.append(dict(model_id=model_id, image=image, **window))
        for k, offset in enumerate(offsets):
            request = pool[index + MAX_MODELS * k]
            rows.append(dict(
                case_id=f"{model_id}-{k:05d}", model_id=model_id, image_name=image,
                arrival_ns=round(offset * 1e9), input_tokens=request["input_tokens"],
                output_tokens=request["output_tokens"],
                shape=f"{request['input_tokens']}/{request['output_tokens']}", text=request["text"],
                references={}, source="W3 " + window["trace"] + " arrivals over W2 ShareGPT",
                source_index=request["source_index"], source_id=request["source_id"],
                arrival_source=window["trace"], arrival_source_row=window["start_row"] + k))
    rows.sort(key=lambda row: (row["arrival_ns"], row["case_id"]))
    return rows, provenance


def scene(name, corpus_name, models, rate, scale):
    instances, copies, seen = {}, {}, set()
    for model_id, image in models:
        (copies if image in seen else instances)[model_id] = IMAGES[image]["device"]
        seen.add(image)
    expected = [dict(catalog=dict(architecture="qwen3", key=row["key"], name=image, source=row["source"]),
                     configuration=dict(hidden_size=row["hidden_size"]), device="vd" + "abcd"[row["device"] - 1])
                for image, row in IMAGES.items() if row["device"] > 1]
    small = IMAGES["Qwen3-0.6B"]
    distinct = sorted({image for _, image in models}, key=lambda image: IMAGES[image]["device"])
    eights = sum(1 for _, image in models if "8B" in image)
    return {
        "engine": "modelos",
        "inputs": INPUTS,
        "profile": "small",
        "ready_timeout_s": 900,
        "request_timeout_ms": 120000,
        "corpus": f"bench/corpora/{corpus_name}.jsonl",
        "scene": {
            "model": "Qwen3-0.6B",
            "model_names": {model_id: image for model_id, image in models},
            "model_instances": instances,
            "source_copies": copies,
            "replay_time_scale": 1.0,
            "slo": dict(scale=scale, source=SLO_SOURCE, models={model_id: dict(SLO) for model_id, _ in models}),
        },
        "expected_model": dict(catalog=dict(architecture="qwen3", key=small["key"], name="Qwen3-0.6B",
                                            source=small["source"]),
                               configuration=dict(hidden_size=small["hidden_size"])),
        "expected_models": expected,
        "artifacts": [dict(path=f"bench/corpora/{corpus_name}.jsonl", immutable=True),
                      dict(path=f"bench/corpora/{corpus_name}.manifest.json", immutable=True)],
        "measurement_policy": ("per-model SLO attainment against each model's own TTFT and time-a-token "
                               "targets times the scale (client scaled_slo), completion counts, and the "
                               "fixed interactive and 100 ms tiers; text differences report-only"),
        "boundary": (f"RQ1 point {name}: one ModelOS owner, one 32 GiB guest, the four Images of {INPUTS} "
                     f"(Qwen3-0.6B vda, Qwen3-8B vdb, Qwen3Guard-Gen-0.6B vdc, Qwen3Guard-Gen-8B vdd). "
                     f"{len(models)} logical models ({eights} 8B), one Instance each: the boot Instance of "
                     f"each checkpoint's first model, a source copy (private weights and KV) for every "
                     f"other; distinct checkpoints here: {', '.join(distinct)}. Each model replays its own "
                     f"W3 window (Azure LLM conversation trace for even models, BurstGPT for odd) dilated "
                     f"to {rate:g} requests a second over {DURATION_S:g} s and rotated by a fixed phase; "
                     f"requests are W2 ShareGPT chat turns in the Qwen3 template (prompt <= 1024, total "
                     f"<= 2048 tokens). SLO per model: MLPerf server (TTFT 2 s, time a token 100 ms) times "
                     f"{scale:g}; the request carries that TTFT as its deadline. Runtime idle pressure "
                     f"decides parking; no scene park, unload or VRAM share. Built by eval/traces/rq1.py."),
    }


def agentx_within(path, context):
    """How many AgentX requests (main and subagent) fit the 0.6B and 8B context."""
    total = fit = 0
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            for r in json.loads(line).get("requests", []):
                for x in (r.get("requests", []) if r.get("type") == "subagent" else [r]):
                    total += 1
                    fit += int(x["in"]) + int(x["out"]) <= context
    return dict(requests=total, within_context=fit, context=context)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--traces", type=Path, default=paths["datasets"] / "traces")
    p.add_argument("--dataset", type=Path, default=Path(paths["engine"]) / "data/ShareGPT.json")
    p.add_argument("--corpora", type=Path, required=True, help="where the corpora are written")
    p.add_argument("--scenes", type=Path, default=ROOT / "eval/bench/experiments/rq1")
    p.add_argument("--links", type=Path, default=ROOT / "eval/bench/corpora")
    p.add_argument("--agentx", type=Path, default=Path("/workspaces/modelos/assets/agentx/traces.jsonl"))
    a = p.parse_args()
    from build import load_sources
    sources = load_sources(a.traces)
    stamps = {name: sorted(row["source_arrival_s"] for row in sources[name]) for name in TRACES}
    biggest = max(round(max(RATES) * DURATION_S), round(RATE * DURATION_S))
    pool = pool_of(a.dataset, MAX_MODELS * biggest)
    w1 = agentx_within(a.agentx, 8192) if a.agentx.is_file() else None
    points = [(f"rq1-count-{n}", f"rq1-count-{n}", n, RATE, 1.0) for n in COUNTS]
    points += [(f"rq1-rate-{tag(r)}", f"rq1-rate-{tag(r)}", FIXED_COUNT, r, 1.0) for r in RATES]
    points += [(f"rq1-slo-{tag(s)}", f"rq1-count-{FIXED_COUNT}", FIXED_COUNT, RATE, s) for s in SCALES]
    a.corpora.mkdir(parents=True, exist_ok=True)
    a.scenes.mkdir(parents=True, exist_ok=True)
    summary = []
    for name, corpus_name, count, rate, scale in points:
        models = lineup(count)
        target = a.corpora / f"{corpus_name}.jsonl"
        if not target.exists():
            rows, provenance = corpus(models, rate, stamps, pool)
            manifest = dict(
                corpus=corpus_name, models=[dict(model_id=m, image=i, device=IMAGES[i]["device"]) for m, i in models],
                rate_per_model_rps=rate, duration_s=DURATION_S, requests=len(rows), windows=provenance,
                arrivals="W3: per-model windows of azure-conv.csv (even models) and burst-first20000.csv (odd), "
                         "uniformly dilated to the rate, rotated by a seeded per-model phase",
                requests_source="W2: ShareGPT first user turns, sharegpt.py 1x filter, Qwen3 chat template, "
                                "recorded answer length; model i's k-th request is pool[i + 16k]",
                tokenizer=TOKENIZER, sharegpt=str(a.dataset), traces=str(a.traces), seed=SEED,
                input_tokens_median=sorted(r["input_tokens"] for r in rows)[len(rows) // 2],
                output_tokens_median=sorted(r["output_tokens"] for r in rows)[len(rows) // 2],
                agentx=w1, references="none; text differences report-only",
                builder="eval/traces/rq1.py")
            with target.open("x", encoding="utf-8") as out:
                for row in rows:
                    out.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            (a.corpora / f"{corpus_name}.manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        for suffix in (".jsonl", ".manifest.json"):
            link = a.links / (corpus_name + suffix)
            if not link.exists() and not link.is_symlink():
                link.symlink_to(a.corpora / (corpus_name + suffix))
        path = a.scenes / f"{name}-modelos.json"
        path.write_text(json.dumps(scene(name, corpus_name, models, rate, scale), indent=1) + "\n")
        summary.append(dict(scene=path.name, corpus=corpus_name, models=count, rate=rate, scale=scale))
    print(json.dumps(dict(points=summary, pool=len(pool), agentx=w1)))


if __name__ == "__main__":
    main()
