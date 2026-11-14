#!/usr/bin/env python3
"""CPU-only trace statistics; occupancy estimates are NOT GPU batch measurements."""

import argparse
import collections
import json
import math
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent


def quantile(xs, p):
    return sorted(xs)[max(0, math.ceil(len(xs) * p) - 1)] if xs else None


def histogram(xs):
    bins = [0, 1, 4, 16, 32, 64, 128]
    c = collections.Counter()
    for x in xs:
        label = next((str(v) for v in bins if x <= v), ">128")
        c[label] += 1
    return {k: v / len(xs) for k, v in c.items()}


def occupancy(rows, service):
    # Infinite-server offered overlap. No queueing, GPU batch effects or max-128
    # admission; this is a sensitivity model, not a prediction of achieved batch.
    events = collections.defaultdict(int)
    for row in rows:
        t = row["arrival_ns"] / 1e9
        events[t] += 1
        events[t + service(row)] -= 1
    last = 0
    active = 0
    duration = collections.Counter()
    for stamp, delta in sorted(events.items()):
        duration[active] += stamp - last
        active += delta
        last = stamp
    total = sum(duration.values())
    bins = collections.Counter()
    for n, seconds in duration.items():
        key = next((str(b) for b in [0, 1, 4, 16, 32, 64, 128] if n <= b), ">128")
        bins[key] += seconds
    return dict(
        time_fraction={k: v / total for k, v in bins.items()},
        max=max(duration),
        mean=sum(k * v for k, v in duration.items()) / total,
    )


def prefixes(rows, capacity=None):
    # Instantaneous publication after each request: optimistic cache/recompute
    # ceiling. Same-timestamp requests do NOT imply already-computed KV hits.
    lru = collections.OrderedDict()
    hit = 0
    total = 0
    keys = set()
    for r in rows:
        path = []
        request_keys = []
        for h in r.get("prefix_hash_ids", [])[: r["input_tokens"] // 512]:
            path.append(h)
            request_keys.append(tuple(path))
        chain = True
        for key in request_keys:
            total += 512
            keys.add(key)
            if chain and key in lru:
                hit += 512
            else:
                chain = False
        # Touch all lookups only after computing the request's longest prefix.
        for key in request_keys:
            lru.pop(key, None)
            lru[key] = True
            if capacity is not None:
                while len(lru) > capacity // 512:
                    lru.popitem(last=False)
    return dict(
        reusable_full_tokens=hit,
        total_full_tokens=total,
        fraction_of_input_tokens=hit / sum(r["input_tokens"] for r in rows),
        unique_full_blocks=len(keys),
        unique_full_tokens=len(keys) * 512,
    )


def analyze(rows):
    a = [r["arrival_ns"] / 1e9 for r in rows]
    gaps = [b - a for a, b in zip(a, a[1:])]
    mean = statistics.mean(gaps)
    seconds = collections.Counter(int(t) for t in a)
    # Include every empty one-second bucket across the entire arrival window.
    counts = [seconds[i] for i in range(math.floor(a[-1]) + 1)]
    bymodel = collections.defaultdict(list)
    for r in rows:
        bymodel[r["model_id"]].append(r["arrival_ns"] / 1e9)
    result = dict(
        requests=len(rows),
        span_s=a[-1],
        input_mean=statistics.mean(r["input_tokens"] for r in rows),
        output_mean=statistics.mean(r["output_tokens"] for r in rows),
        input_p50=quantile([r["input_tokens"] for r in rows], 0.5),
        input_p99=quantile([r["input_tokens"] for r in rows], 0.99),
        input_le128=sum(r["input_tokens"] <= 128 for r in rows) / len(rows),
        output_eq1=sum(r["output_tokens"] == 1 for r in rows) / len(rows),
        output_le16=sum(r["output_tokens"] <= 16 for r in rows) / len(rows),
        output_le128=sum(r["output_tokens"] <= 128 for r in rows) / len(rows),
        gap_cv=statistics.pstdev(gaps) / mean,
        gap_p50_s=quantile(gaps, 0.5),
        gap_p99_s=quantile(gaps, 0.99),
        gap_max_s=max(gaps),
        simultaneous_fraction=sum(g == 0 for g in gaps) / len(gaps),
        gap_gt5s=sum(g > 5 for g in gaps),
        count_fano_1s=statistics.pvariance(counts) / statistics.mean(counts),
        peak_1s=max(counts),
        offered_overlap={
            str(s) + "s": occupancy(rows, lambda r, s=s: s) for s in [0.02, 0.2, 1, 5]
        },
        model_count=len(bymodel),
    )
    if rows[0].get("prefix_hash_ids"):
        result["prefix_optimistic"] = {
            str(c): prefixes(rows, c) for c in [4096, 16384, 65536, 262144, None]
        }
    if len(bymodel) > 1:
        gaps_m = [b - a for times in bymodel.values() for a, b in zip(times, times[1:])]
        result["models"] = dict(
            counts={k: len(v) for k, v in sorted(bymodel.items())},
            top1_fraction=max(map(len, bymodel.values())) / len(rows),
            top4_fraction=sum(sorted(map(len, bymodel.values()), reverse=True)[:4]) / len(rows),
            gap_p50_s=quantile(gaps_m, 0.5),
            gap_p99_s=quantile(gaps_m, 0.99),
            gap_max_s=max(gaps_m),
            gap_gt5s_fraction=sum(x > 5 for x in gaps_m) / len(gaps_m),
            # Instantaneous arrival + fixed keepalive: model-seconds across the
            # arrival window, censored at run end; no real weight footprint claim.
            parking={},
        )
        horizon = a[-1]
        for keep in [1, 5, 30, 60]:
            resident = 0
            for times in bymodel.values():
                end = 0
                for t in times:
                    stop = min(horizon, t + keep)
                    resident += max(0, stop - max(end, t))
                    end = max(end, stop)
            result["models"]["parking"][str(keep)] = dict(
                resident_model_seconds=resident,
                saved_model_seconds=len(bymodel) * horizon - resident,
                fraction_saved=1 - resident / (len(bymodel) * horizon),
            )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--traces", type=Path, default=HERE)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--source-time",
        action="store_true",
        help="Use original trace seconds, not dilated replay offsets",
    )
    a = p.parse_args()
    result = {}
    for path in sorted(a.traces.glob("*.jsonl")):
        if path.name == "smoke.jsonl":
            continue
        rows = [json.loads(line) for line in path.open() if line.strip()]
        if a.source_time:
            origin = rows[0]["source_arrival_s"]
            rows = [dict(r, arrival_ns=round((r["source_arrival_s"] - origin) * 1e9)) for r in rows]
        result[path.stem] = analyze(rows)
    a.output.write_text(
        json.dumps(
            dict(
                boundary="CPU-only trace statistics; hypothetical fixed-lifetime overlap; optimistic instantaneous KV publication; NOT GPU results",
                traces=result,
            ),
            indent=2,
        )
        + "\n"
    )
    for name, d in result.items():
        print(
            name,
            json.dumps(
                {
                    k: d[k]
                    for k in [
                        "requests",
                        "input_mean",
                        "output_mean",
                        "output_eq1",
                        "output_le16",
                        "gap_cv",
                        "gap_max_s",
                        "peak_1s",
                        "simultaneous_fraction",
                    ]
                }
            ),
        )
        if "prefix_optimistic" in d:
            print("prefix", d["prefix_optimistic"])
        if "models" in d:
            print("models", d["models"])


if __name__ == "__main__":
    main()
