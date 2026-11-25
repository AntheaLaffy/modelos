#!/usr/bin/env python3
"""Motivation M2 (docs/osdi/experiments.md, quotes 446, 447): static VRAM shares
across models sit mostly idle.

Reads W3's per-model arrivals: the Azure Functions 2021 day-1 pool of 32
functions, each standing for one model as the many-model serving papers use it
(`/workspaces/datasets/traces/functions2021-pool32.csv`, selection in
`functions-selection.json`: the lexicographically first 32 app:func with 2 to
128 invocations in day 1, 1,331 invocations). CPU only. Reports per model:
- the fraction of the day's minutes with no arrival;
- the fraction of the day with no invocation in flight, from each invocation's
  recorded start (end minus duration) and duration;
and, for fixed equal shares (each of N models always holding 1/N of the device,
as always-resident processes and MPS shares do), the fraction of VRAM-time held
by models with nothing in flight: the time-weighted mean of that idle fraction.
"""
import argparse
import csv
import json
from pathlib import Path

DAY_S = 86_400


def union_seconds(intervals):
    total, end = 0.0, None
    for a, b in sorted(intervals):
        if end is None or a > end:
            total += b - a
            end = b
        elif b > end:
            total += b - end
            end = b
    return total


def analyse(rows, day_s=DAY_S):
    models = {}
    for r in rows:
        end, duration = float(r["end_timestamp"]), float(r["duration"])
        start = max(0.0, end - duration)
        models.setdefault(r["app"] + ":" + r["func"], []).append((start, min(end, day_s)))
    minutes = day_s // 60
    per = []
    for name, spans in sorted(models.items()):
        active_minutes = {int(a // 60) for a, _ in spans}
        busy = union_seconds(spans)
        per.append(dict(model=name[:16], invocations=len(spans),
                        idle_minutes_fraction=1 - len(active_minutes) / minutes,
                        idle_time_fraction=1 - busy / day_s))
    idle_time = [m["idle_time_fraction"] for m in per]
    idle_min = [m["idle_minutes_fraction"] for m in per]
    return dict(
        models=len(per),
        invocations=sum(m["invocations"] for m in per),
        idle_minutes_fraction=dict(min=min(idle_min), mean=sum(idle_min) / len(idle_min), max=max(idle_min)),
        idle_time_fraction=dict(min=min(idle_time), mean=sum(idle_time) / len(idle_time), max=max(idle_time)),
        fixed_share_vram_time_idle=sum(idle_time) / len(idle_time),
        per_model=per,
    )


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--trace", type=Path, default=Path("/workspaces/datasets/traces/functions2021-pool32.csv"))
    a.add_argument("--out", type=Path, required=True)
    args = a.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    with args.trace.open(newline="") as f:
        result = analyse(list(csv.DictReader(f)))
    result["source"] = dict(trace=str(args.trace), method="eval/m2_model_idle.py")
    (args.out / "m2-model-idle.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "per_model"}, indent=1))


if __name__ == "__main__":
    main()
