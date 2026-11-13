#!/usr/bin/env python3
"""Summarise a kernel capture into the steps a prompt path takes.

Reads `kernel-capture/cupti-*.jsonl` from one job and writes a JSON summary:
the sequence of API calls and kernel launches with their start offsets, so
ModelOS's own prompt path can be compared step by step with Strata's.

The capture records CUPTI callbacks: `callback_api` is an API interval with
start_ns and end_ns, `dependency_op` and `memory_op` carry a correlation to
one. A step here is the API name, how long it took, and how much of that
overlapped the previous step (Strata overlaps copies with kernels; a prompt
path that serialises them shows no overlap).
"""
import json, os, re, sys
from pathlib import Path

# CUPTI writes a numeric callback id; its header carries the names. Read them
# from the toolkit the capture was built against, so a step reads `cuLaunchKernel`
# rather than `307`.
CALLBACK_HEADERS = [
    "/workspaces/build/perf/cuda/nvidia/cu13/include/cupti_driver_cbid.h",
    "/workspaces/venvs/perf-sglang/lib/python3.12/site-packages/nvidia/cu13/include/cupti_driver_cbid.h",
]


def callback_names():
    for path in CALLBACK_HEADERS:
        if not os.path.isfile(path):
            continue
        names = {}
        for line in open(path):
            match = re.match(r"\s*CUPTI_DRIVER_TRACE_CBID_(\w+)\s*=\s*(\d+)", line)
            if match:
                names[int(match.group(2))] = match.group(1)
        if names:
            return names
    return {}


NAMES = callback_names()


def steps(job):
    rows = []
    for path in sorted((Path(job) / "kernel-capture").glob("cupti-*.jsonl")):
        for line in path.read_text().splitlines():
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if record.get("event") == "callback_api" and record.get("start_ns"):
                rows.append(dict(api=NAMES.get(record.get("callback"), str(record.get("callback"))),
                                 start=record["start_ns"], end=record.get("end_ns") or record["start_ns"],
                                 pid=record.get("pid")))
    if not rows:
        return dict(job=str(job), steps=[], boundary="no callback intervals recorded")
    rows.sort(key=lambda r: r["start"])
    origin = rows[0]["start"]
    # An asynchronous call returns before its work finishes, so intervals
    # overlap. The host's own gap to the previous *call* is what a schedule
    # controls: it is the time the host spent waiting rather than issuing.
    # Coverage is the union of the intervals: how much of the wall clock at
    # least one call was in progress. Calls that overlap leave the host free,
    # and the sum of their durations exceeds the wall clock by that overlap.
    out, previous_end, busy = [], origin, 0.0
    covered = 0
    for row in rows:
        gap = max(row["start"] - previous_end, 0)
        span = max(row["end"] - row["start"], 0)
        out.append(dict(step=row["api"], start_ms=round((row["start"] - origin) / 1e6, 3),
                        duration_ms=round(span / 1e6, 3),
                        waited_ms=round(gap / 1e6, 3)))
        covered += max(row["end"] - max(row["start"], previous_end), 0)
        previous_end = max(previous_end, row["end"])
        busy += span
    wall = max(row["end"] for row in rows) - origin
    return dict(job=str(job), origin_ns=origin, count=len(out),
                total_ms=round(wall / 1e6, 3),
                issued_ms=round(busy / 1e6, 3),
                covered_ms=round(covered / 1e6, 3),
                idle_ms=round((wall - covered) / 1e6, 3),
                overlap_ratio=round((busy - wall) / wall, 3) if wall else 0,
                steps=out,
                # The callback stamps are CUPTI's own (cuptiGetTimestamp); the client's request
                # boundaries are CLOCK_MONOTONIC. They are different origins, so a request->first
                # correlation needs a measured bridge or correlation-keyed markers -- not an assumed
                # alignment. Stated here because a reader compares these against request times.
                boundary="CUPTI callback intervals on one GPU, CUPTI clock (cuptiGetTimestamp); "
                         "the client's request times are CLOCK_MONOTONIC, a separate origin")


def main():
    job = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else job / "timeline.json"
    summary = steps(job)
    out.write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({k: summary[k] for k in summary if k != "steps"}, indent=1))


if __name__ == "__main__":
    main()
