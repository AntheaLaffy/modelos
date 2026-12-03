"""Summarize complete and interrupted jobs without changing their receipts."""
import collections
import json
import os
from pathlib import Path
import statistics
import sys


def read(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def summary(job):
    done = read(job / "done.json")
    perf = read(job / "perf-done.json")
    progress = read(job / "client-done.json") or read(job / "client-progress.json")
    measured = perf if perf.get("closed_loops") or perf.get("measurements") else progress or perf
    loops = (measured.get("closed") or measured).get("closed_loops") or ([measured["closed_loop"]] if measured.get("closed_loop") else [])
    groups = collections.defaultdict(list)
    for row in loops:
        groups[row.get("batch"), row.get("input_tokens"), row.get("output_tokens")].append(row)
    rows = []
    for (batch, inputs, outputs), samples in groups.items():
        row = dict(batch=batch, input_tokens=inputs, output_tokens=outputs, samples=len(samples))
        for key in ("latency_s", "client_ttft_s", "output_tokens_per_second"):
            values = [x[key] for x in samples if x.get(key) is not None]
            row[key + "_median"] = statistics.median(values) if values else None
        row["complete"] = sum(x.get("complete_streams", x.get("complete", 0)) for x in samples)
        row["requests"] = sum(x.get("requests", x.get("batch", 0)) for x in samples)
        rows.append(row)
    cold = perf.get("cold_start") or read(job / "cold-start.json").get("samples") or []
    if isinstance(cold, dict):
        cold = [cold]
    cold_row = dict(samples=len(cold), completed=sum(bool(x.get("completed")) for x in cold))
    for key in ("qemu_to_first_ns", "guest_resume_to_first_ns"):
        values = [x[key] for x in cold if x.get(key) is not None]
        cold_row[key + "_median"] = statistics.median(values) if values else None
    return dict(commit=done.get("repo_commit") or done.get("commit"),
                pass_=done.get("pass_"), error=done.get("error"),
                configuration=done.get("configuration"), groups=rows, cold_start=cold_row,
                measurements=measured, cold_samples=cold,
                activation=read(job / "activation-cost.json"),
                windows=read(job / "window-results.json"))


tsv, output, commit, stamp = sys.argv[1:]
scenes = []
for line in Path(tsv).read_text().splitlines():
    scene, limit, code, job, jobs, load, available = line.split("\t")
    scenes.append(dict(scene=scene, limit_seconds=int(limit), bench_exit=code,
                       job=job or None, host_load=None if os.environ.get("REPLAY") else load,
                       mem_available_kib=None if os.environ.get("REPLAY") else int(available),
                       **(summary(Path(jobs) / job) if job else {})))
Path(output).write_text(json.dumps(dict(commit=commit, time=stamp,
    run_url=(f"{os.environ['GITHUB_SERVER_URL']}/{os.environ['GITHUB_REPOSITORY']}/actions/runs/{os.environ['GITHUB_RUN_ID']}"
             if os.environ.get("GITHUB_RUN_ID") else None),
    runner=os.environ.get("RUNNER_NAME"), replay=bool(os.environ.get("REPLAY")),
    receipt=str(Path(tsv).parent), scenes=scenes), indent=2) + "\n")
print(output)
