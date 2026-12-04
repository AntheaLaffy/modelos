#!/usr/bin/env python3
"""Motivation M2 (docs/osdi/experiments.md, quotes 446, 447): static VRAM shares
across models sit mostly idle.

--w3 audits the frozen Azure/BurstGPT arrivals for the current plan. Missing
completion times remain explicit gaps. The default CSV mode below retains the
earlier Functions analysis as a separate observation.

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
import os
from pathlib import Path
import subprocess
from datetime import datetime, timezone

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
    a.add_argument("--w3", type=Path, help="Audit frozen Azure/BurstGPT inputs for M2, without assuming service times")
    a.add_argument("--reports", type=Path, help="Read existing suite receipts for model-linked replay intervals and resident process footprints")
    a.add_argument("--out", type=Path, required=True)
    args = a.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    if args.w3:
        result = audit_w3(args.w3, [json.loads(p.read_text()) for p in sorted(args.reports.glob("*.json"))] if args.reports else ())
        (args.out / "m2-w3.json").write_text(json.dumps(result, indent=1) + "\n")
        print(json.dumps(result, indent=1))
        return
    with args.trace.open(newline="") as f:
        result = analyse(list(csv.DictReader(f)))
    result["source"] = dict(trace=str(args.trace), method="eval/m2_model_idle.py")
    (args.out / "m2-model-idle.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "per_model"}, indent=1))


def audit_w3(directory, reports=()):
    """Retain missing completion/assignment inputs instead of inventing occupancy."""
    statistics, figures, missing = [], [], []
    reason = ("No request end time or service duration in the frozen input. "
              "Arrival gaps and token lengths do not determine in-flight idle time.")
    for name in ("azure-code", "azure-conv", "burst"):
        path = directory / (name + ".jsonl")
        with path.open() as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
        times = sorted(row["source_arrival_s"] for row in rows)
        gaps = sorted(b - a for a, b in zip(times, times[1:]))
        statistics.append(dict(trace="eval/traces/" + path.name, requests=len(rows),
            source_span_s=times[-1] - times[0], fields=sorted(set().union(*(r.keys() for r in rows))),
            original_model_labels=sorted({r["original_model"] for r in rows if "original_model" in r}),
            replay_models=sorted({r["model_id"] for r in rows}),
            gap_p50_s=gaps[len(gaps)//2], gap_max_s=max(gaps), missing=reason))
        coordinates = [(name, "idle_time_fraction", reason)]
        coordinates += [(f"{name}-count-{n}", "idle_vram_bytes", reason +
            " Also requires matching RQ1 per-model measured resident footprints; "
            "the assignments in rq1-count-*.manifest.json do not supply those measurements.") for n in (2, 4, 6, 8, 12, 16)]
        for point, metric, why in coordinates:
            figures.append(dict(part="M2", scene=name, point=point, model="trace", source="eval/traces/" + path.name,
                metrics={metric: dict(value=None, n=None, boundary=why)}, missing=why))
            missing.append(f"M2.{point}.{metric}: {why}")
    # Existing timed batches provide replay intervals and ready-process NVML
    # bytes. Keep their own corpora and clocks; do not substitute them for the
    # original W3 requests or stretch measured service times with arrival gaps.
    observations, resident = {}, {}
    for report in reports:
        for part in report.get('parts', {}).values():
            for job in part.get('jobs', []):
                if not job.get('job'):
                    continue
                folder = Path(job['job'])
                resources = folder/'lifecycle/resident-resources.json'
                footprints = json.loads(resources.read_text()) if resources.is_file() else {}
                if resources.is_file():
                    resident[str(resources)] = dict(commit=report.get('commit'), runner=report.get('runner'),
                        job=str(folder), points=job.get('points'), source=str(resources), **footprints)
                for config in sorted(folder.glob('*-config.json')):
                    cfg = json.loads(config.read_text())
                    corpus = Path(cfg.get('replay') or '')
                    if not corpus.is_file():
                        continue
                    planned = [json.loads(line) for line in corpus.read_text().split('\n') if line.strip()]
                    if not any(row.get('arrival_source') or row.get('source') in ('azure-code', 'azure-conv', 'burst') for row in planned):
                        continue
                    raw = folder/(config.name.removesuffix('-config.json')+'-observed.jsonl')
                    if config.name == 'requests-config.json' and not raw.is_file():
                        raw = folder/'observed.jsonl'
                    if not raw.is_file():
                        continue
                    observed = [json.loads(line) for line in raw.read_text().split('\n') if line.strip()]
                    # The original request_index is the key even for repeated case IDs.
                    linked = [dict(model_id=row.get('model_id'), case_id=row.get('case_id'),
                        arrival_source=planned[i].get('arrival_source', planned[i].get('source')),
                        arrival_source_row=planned[i].get('arrival_source_row', planned[i].get('source_row')),
                        image_name=planned[i].get('image_name'), due_offset_ns=row.get('due_offset_ns'),
                        done_offset_ns=row.get('done_offset_ns'), complete=row.get('complete'))
                        for row in observed if isinstance((i := row.get('request_index')), int) and 0 <= i < len(planned)]
                    observations[str(raw)] = dict(commit=report.get('commit'), runner=report.get('runner'),
                        job=str(folder), corpus=str(corpus), request_source=str(raw),
                        resident_source=str(resources) if resources.is_file() else None,
                        request_intervals=linked,
                        boundary='Observed replay due-to-done intervals and pre-arrival NVML process bytes; original request_index links the frozen replay corpus. These are replay windows, not original W3 service times.')
    return dict(time=datetime.now(timezone.utc).isoformat(),
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=directory, text=True).strip(),
        runner=os.environ.get("RUNNER_NAME", "modelos-lab"), cpu_affinity=sorted(os.sched_getaffinity(0)), gpu_started=False,
        command="python3 eval/m2_model_idle.py --w3 eval/traces --out <receipt-directory>",
        boundary="CPU-only input audit at original source timestamps; commit identifies frozen inputs. Original-source service times are not inferred from replay windows; measured replay footprints and intervals retain their own sources.",
        source_statistics=statistics, resident_footprints=list(resident.values()),
        replay_observations=list(observations.values()),
        figure_numbers=figures, missing_outputs=missing)


if __name__ == "__main__":
    main()
