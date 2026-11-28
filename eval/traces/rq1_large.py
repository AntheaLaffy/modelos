#!/usr/bin/env python3
"""RQ1 with the 27B and Flash (quote 470): AgentX long-context sessions beside the small models.

Quote 470: "所有实验都必须 27b 和 flash offload 都有, 也要有长上下文". Each point holds the 27B
(Qwen3.8-27B-NVFP4, the native Image on vda) and a Flash Instance (Qwen3.8-Flash-Next, the graph
Image, its experts offloaded to RAM), both serving W1 AgentX eval sessions at their recorded long
contexts: the two-lane selection of `agentx-eval-c2-27b-flash` (built for agent-27b-flash-modelos),
of which each point keeps the first SESSIONS sessions a model, every turn sent once its answer and
recorded tool gap have passed, subagents fanning out as recorded. Beside them n - 2 small models
from `eval/traces/rq1.py`, alternating Qwen3-0.6B and Qwen3Guard-Gen-0.6B (the 27B and Flash are the
large models here), each its own W3 window over W2 ShareGPT at 0.5 requests a second over 600 s,
exactly as RQ1's small points. Points: n = 2, 4, 6, 8.

SLO. The small models keep MLPerf server (TTFT 2 s, 100 ms a token). The 27B and Flash take
MLPerf's long-context server class (Llama-3.1-405B: TTFT 6 s, 175 ms a token). Each request
carries its TTFT as its deadline, as in RQ1.

    /workspaces/venvs/perf-sglang/bin/python eval/traces/rq1_large.py \\
        --corpora /workspaces/modelos/assets/rq1/corpora
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rq1  # noqa: E402

ROOT = rq1.ROOT
COUNTS = (2, 4, 6, 8)
SESSIONS = 2
INPUTS = "kernels/capture/image/inputs-rq1-large.json"
AGENTX = ROOT / "eval/bench/corpora/agentx-eval-c2-27b-flash.jsonl"
LARGE = {
    "qwen3.8-27b-nvfp4": "Qwen3.8-27B-NVFP4",
    "qwen3.8-flash-next-iq3_s": "Qwen3.8-Flash-Next",
}
# Image indices in INPUTS: the 27B (vda), Qwen3-0.6B (vdb), Qwen3Guard-Gen-0.6B (vdc), then the
# graph Image, whose weights and parts take the next two disks (tools/build.py graph_images).
SMALL = {"Qwen3-0.6B": dict(device=2, disk="vdb"), "Qwen3Guard-Gen-0.6B": dict(device=3, disk="vdc")}
FLASH_DEVICE = 4
LARGE_SLO = dict(ttft_ms=6000, tpot_ms=175)
LARGE_SLO_SOURCE = "MLPerf Inference server, Llama-3.1-405B (long context): TTFT <= 6 s, TPOT <= 175 ms"


def small_lineup(count):
    """(model_id, Image) of the small models beside the two large ones."""
    images = ("Qwen3-0.6B", "Qwen3Guard-Gen-0.6B")
    return [(f"rq1-m{i:02d}", images[i % 2]) for i in range(count)]


def agentx_rows(sessions):
    """The first `sessions` AgentX sessions of each large model, closed under `after`."""
    rows = [json.loads(line) for line in AGENTX.read_text(encoding="utf-8").splitlines() if line.strip()]
    keep, groups = [], {}
    for row in rows:
        model = row["model_id"]
        seen = groups.setdefault(model, [])
        if row["prefix_group"] not in seen:
            seen.append(row["prefix_group"])
        if seen.index(row["prefix_group"]) < sessions:
            keep.append(row)
    names = {row["case_id"] for row in keep}
    missing = [row["case_id"] for row in keep for name in row.get("after") or () if name not in names]
    if missing:
        raise SystemExit(f"after names a dropped case: {missing[:3]}")
    return keep


def scene(name, corpus_name, small):
    instances, copies, seen = {}, {}, set()
    for model_id, image in small:
        (copies if image in seen else instances)[model_id] = SMALL[image]["device"]
        seen.add(image)
    copies["qwen3.8-flash-next-iq3_s"] = FLASH_DEVICE
    names = dict(LARGE, **{model_id: image for model_id, image in small})
    slo = {model_id: dict(LARGE_SLO) for model_id in LARGE}
    slo.update({model_id: dict(rq1.SLO) for model_id, _ in small})
    expected = [dict(catalog=dict(architecture="qwen3", key=rq1.IMAGES[image]["key"], name=image,
                                  source=rq1.IMAGES[image]["source"]),
                     configuration=dict(hidden_size=rq1.IMAGES[image]["hidden_size"]), device=row["disk"])
                for image, row in SMALL.items()]
    return {
        "engine": "modelos",
        "inputs": INPUTS,
        "profile": "offload",
        "ready_timeout_s": 1800,
        "request_timeout_ms": 1800000,
        "corpus": f"bench/corpora/{corpus_name}.jsonl",
        "data_disks": [{"path": "/local-nvme/models/strata-resident/iq3_s/pack-iq3_s-ed59f920.raw"}],
        "scene": {
            "model": "Qwen3.8-27B-NVFP4",
            "closed_clients": True,
            "think_s": 2,
            "replay_time_scale": 1.0,
            "model_names": names,
            "model_instances": instances,
            "source_copies": copies,
            "slo": dict(scale=1.0, source=f"{LARGE_SLO_SOURCE} for the 27B and Flash; {rq1.SLO_SOURCE}",
                        models=slo),
        },
        "expected_models": expected,
        "artifacts": [dict(path="/local-nvme/models/strata-resident/iq3_s/pack-iq3_s-ed59f920.raw", immutable=True),
                      dict(path=f"bench/corpora/{corpus_name}.jsonl", immutable=True),
                      dict(path=f"bench/corpora/{corpus_name}.manifest.json", immutable=True)],
        "measurement_policy": ("per-model SLO attainment against each model's own TTFT and time-a-token "
                               "targets (client scaled_slo), completion counts; text differences report-only"),
        "boundary": (f"RQ1 point {name} (quote 470): one ModelOS owner, one guest of the offload profile, "
                     f"the Images of {INPUTS}: the 27B NVFP4 (vda), Qwen3-0.6B (vdb), Qwen3Guard-Gen-0.6B "
                     f"(vdc) and Qwen3.8-Flash-Next as the graph Image (weights and parts on the next two "
                     f"disks). {2 + len(small)} logical models: the 27B and a Flash Instance serve the first "
                     f"{SESSIONS} AgentX eval sessions each of agentx-eval-c2-27b-flash (closed agents, "
                     f"recorded tool gaps, subagents fanned out, long contexts); {len(small)} small models "
                     f"each replay their own W3 window at {rq1.RATE:g} requests a second over "
                     f"{rq1.DURATION_S:g} s on W2 ShareGPT, as eval/traces/rq1.py. SLO: the 27B and Flash "
                     f"TTFT 6 s and 175 ms a token, the small models TTFT 2 s and 100 ms a token; each "
                     f"request carries its TTFT as its deadline. Runtime pressure decides parking; no scene "
                     f"park, unload or VRAM share. Built by eval/traces/rq1_large.py."),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--traces", type=Path, default=rq1.paths["datasets"] / "traces")
    p.add_argument("--dataset", type=Path, default=Path(rq1.paths["engine"]) / "data/ShareGPT.json")
    p.add_argument("--corpora", type=Path, required=True, help="where the corpora are written")
    p.add_argument("--scenes", type=Path, default=ROOT / "eval/bench/experiments/rq1")
    p.add_argument("--links", type=Path, default=ROOT / "eval/bench/corpora")
    a = p.parse_args()
    from build import load_sources
    sources = load_sources(a.traces)
    stamps = {name: sorted(row["source_arrival_s"] for row in sources[name]) for name in rq1.TRACES}
    pool = rq1.pool_of(a.dataset, rq1.MAX_MODELS * round(rq1.RATE * rq1.DURATION_S))
    large = agentx_rows(SESSIONS)
    a.corpora.mkdir(parents=True, exist_ok=True)
    a.scenes.mkdir(parents=True, exist_ok=True)
    summary = []
    for count in COUNTS:
        name = corpus_name = f"rq1-large-count-{count}"
        small = small_lineup(count - 2)
        target = a.corpora / f"{corpus_name}.jsonl"
        if not target.exists():
            rows, provenance = rq1.corpus(small, rq1.RATE, stamps, pool)
            rows = [dict(row, after=[], client=row["model_id"], tool_s=None, prefix_group="") for row in rows]
            rows += large
            rows.sort(key=lambda row: (int(row["arrival_ns"]), row["case_id"]))
            manifest = dict(
                corpus=corpus_name, quote=470,
                large=dict(models=LARGE, sessions_per_model=SESSIONS, requests=len(large),
                           source=str(AGENTX.relative_to(ROOT)),
                           input_tokens_median=sorted(int(r["input_tokens"]) for r in large)[len(large) // 2],
                           input_tokens_max=max(int(r["input_tokens"]) for r in large), slo=LARGE_SLO),
                small=[dict(model_id=m, image=i, device=SMALL[i]["device"]) for m, i in small],
                windows=provenance, rate_per_small_model_rps=rq1.RATE, duration_s=rq1.DURATION_S,
                requests=len(rows), tokenizer=rq1.TOKENIZER, sharegpt=str(a.dataset), seed=rq1.SEED,
                builder="eval/traces/rq1_large.py")
            with target.open("x", encoding="utf-8") as out:
                for row in rows:
                    out.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            (a.corpora / f"{corpus_name}.manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        for suffix in (".jsonl", ".manifest.json"):
            link = a.links / (corpus_name + suffix)
            if not link.exists() and not link.is_symlink():
                link.symlink_to(a.corpora / (corpus_name + suffix))
        path = a.scenes / f"{name}-modelos.json"
        path.write_text(json.dumps(scene(name, corpus_name, small), indent=1) + "\n")
        summary.append(dict(scene=path.name, corpus=corpus_name, models=count, large_requests=len(large)))
    print(json.dumps(dict(points=summary)))


if __name__ == "__main__":
    main()
