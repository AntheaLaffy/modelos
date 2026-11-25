#!/usr/bin/env python3
"""Motivation M3 (docs/osdi/experiments.md, quotes 446, 447): agent sessions hold
large state through long gaps.

Streams the AgentX traces (SemiAnalysis cc-traces-weka-062126-256k, Apache-2.0)
and reports, CPU only:
- the recorded gap before each request (`think_time`: the agent's tool calls and
  the user, between an answer and the session's next request), main agents and
  subagents apart;
- prompt lengths;
- each session's peak context and the 27B's KV at that context, against the VRAM
  left beside the 27B's weights on the RTX 5090;
- how much of a session's KV residency (bytes x seconds) falls in those gaps
  rather than in the model's own work (`api_time`).

Every constant is a measured value named with its receipt; nothing is modelled
beyond multiplying them.
"""
import argparse
import json
from pathlib import Path

# 27B (NVFP4 hybrid, MTP) state bytes, a fixed part per Instance plus a part
# per token, from three measured layouts that lie on one line: 9,139,388,416 B
# for 34,793 tokens (ROLE_STATE_GROWTH backing_wait, job
# q27-shared-agent-full-context-functional-20261124/r14c) and 11,068,768,256 B
# for 90,260 tokens (ROLE_IMAGE state_growth_reserved, guest-r4) give the two
# parts; the third, 8,214,544,384 B for 8,192 tokens (ROLE_NATIVE_RESOURCES
# kv_bytes, r14c), lies within 0.5 MB of the line. 5cda484c9 divided one
# point by its tokens and so spread the fixed part over every token.
KV_BYTES_PER_TOKEN = (11_068_768_256 - 9_139_388_416) // (90_260 - 34_793)
KV_FIXED_27B = 9_139_388_416 - 34_793 * KV_BYTES_PER_TOKEN
# VRAM free before any model loads: 31.44 GiB (docs/numbers.md number 10,
# ROLE_MEMORY before_models). The 27B's weights 20,999,155,712 B, rotary table
# 98,566,144 B and Instance workspace 929,263,872 B (ROLE_NATIVE_BODY and
# ROLE_NATIVE_ROUNDS lines, job q27-shared-agent-full-context-functional-20261124/r14c).
VRAM_FREE = int(31.44 * 2**30)
WEIGHTS_27B = 20_999_155_712 + 98_566_144 + 929_263_872
# What the Instance's fixed state leaves for the sessions' KV beside its weights.
KV_ROOM_27B = VRAM_FREE - WEIGHTS_27B - KV_FIXED_27B
CONTEXT_27B = 262_144
# Gaps are also reported capped: the longest recorded gaps (days) are a person
# leaving the session, which would dominate an uncapped sum.
CAPS = (None, 600, 60)


def quantiles(values, points=(0.5, 0.9, 0.99)):
    if not values:
        return {}
    s = sorted(values)
    out = {f"p{int(p * 100)}": s[min(len(s) - 1, int(p * len(s)))] for p in points}
    out["max"] = s[-1]
    out["n"] = len(s)
    return out


def walk(requests, subagent, gaps, prompts, residency, peak):
    """One session's requests in order; returns its peak context."""
    context = 0
    for r in requests:
        if r.get("type") == "subagent":
            peak = max(peak, walk(r.get("requests") or [], True, gaps, prompts, residency, 0))
            continue
        if "in" not in r:
            continue
        gap = r.get("think_time")
        tokens = min(r["in"] + r.get("out", 0), CONTEXT_27B)
        if gap is not None and gap >= 0:
            gaps["sub" if subagent else "main"].append(gap)
            # The context held before this request (the previous turn's)
            # waits through the gap; the new one is busy for api_time.
            for cap in CAPS:
                residency[f"idle_{cap}"] += context * KV_BYTES_PER_TOKEN * (gap if cap is None else min(gap, cap))
        residency["busy"] += tokens * KV_BYTES_PER_TOKEN * r.get("api_time", 0.0)
        prompts.append(r["in"])
        context = tokens
        peak = max(peak, tokens)
    return peak


def analyse(lines):
    gaps = {"main": [], "sub": []}
    prompts, peaks = [], []
    residency = {"busy": 0.0, **{f"idle_{cap}": 0.0 for cap in CAPS}}
    sessions = 0
    for line in lines:
        if not line.strip():
            continue
        trace = json.loads(line)
        sessions += 1
        peaks.append(walk(trace["requests"], False, gaps, prompts, residency, 0))
    kv_peak = [p * KV_BYTES_PER_TOKEN for p in peaks]
    every = gaps["main"] + gaps["sub"]
    def idle_fraction(cap):
        idle = residency[f"idle_{cap}"]
        return idle / (idle + residency["busy"]) if idle + residency["busy"] else None
    return dict(
        sessions=sessions,
        requests=len(prompts),
        gap_s=dict(main=quantiles(gaps["main"]), sub=quantiles(gaps["sub"]),
                   over_1s=sum(g > 1 for g in every) / len(every) if every else None,
                   over_10s=sum(g > 10 for g in every) / len(every) if every else None,
                   over_60s=sum(g > 60 for g in every) / len(every) if every else None),
        prompt_tokens=dict(quantiles(prompts),
                           at_least_32k=sum(p >= 32_768 for p in prompts) / len(prompts) if prompts else None,
                           at_least_128k=sum(p >= 131_072 for p in prompts) / len(prompts) if prompts else None),
        session_peak_tokens=quantiles(peaks),
        kv_27b=dict(bytes_per_token=KV_BYTES_PER_TOKEN, fixed_bytes=KV_FIXED_27B,
                    instance_state_at_full_context_bytes=KV_FIXED_27B + CONTEXT_27B * KV_BYTES_PER_TOKEN,
                    room_bytes=KV_ROOM_27B,
                    room_tokens=int(KV_ROOM_27B / KV_BYTES_PER_TOKEN),
                    full_context_bytes=CONTEXT_27B * KV_BYTES_PER_TOKEN,
                    session_peak_bytes=quantiles(kv_peak),
                    sessions_over_room=sum(k > KV_ROOM_27B for k in kv_peak) / len(kv_peak) if kv_peak else None),
        kv_residency=dict(idle_fraction=idle_fraction(None),
                          idle_fraction_gaps_capped_600s=idle_fraction(600),
                          idle_fraction_gaps_capped_60s=idle_fraction(60),
                          idle_gb_s=residency["idle_None"] / 1e9, busy_gb_s=residency["busy"] / 1e9,
                          boundary="KV held from one request to the next of the same session; "
                                   "idle = through the recorded gap, busy = during the request's api_time"),
    )


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--traces", type=Path, default=Path("/workspaces/modelos/assets/agentx/traces.jsonl"))
    a.add_argument("--out", type=Path, required=True)
    args = a.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    with args.traces.open() as f:
        result = analyse(f)
    result["source"] = dict(traces=str(args.traces), method="eval/m3_agentx_state.py")
    (args.out / "m3-agentx-state.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
