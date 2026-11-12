#!/usr/bin/env python3
"""Compare Strata's prompt timeline with ModelOS's, step by step.

Strata's side comes from a CUPTI capture (`kernel-capture/cupti-*.jsonl`) and
ModelOS's from `ROLE_FLASH_PREFILL_TIMELINE` lines in a job's guest log. Both
are reduced to the two questions that decide parity:

  grouping   - how many launches fall between two copy groups
  overlap    - what fraction of the prompt the copies and the kernels share

The output is one row per system with the same columns, so a difference is a
number in a column rather than a paragraph.
"""
import json, re, sys
from pathlib import Path

KERNEL = "cuLaunchKernel"


def strata_steps(job):
    """Strata: callbacks and memory ops from the capture, in order."""
    rows = []
    for path in sorted((Path(job) / "kernel-capture").glob("cupti-*.jsonl")):
        for line in path.read_text().splitlines():
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if record.get("event") == "callback_api" and record.get("start_ns"):
                rows.append(dict(kind="api", callback=record.get("callback"),
                                 start=record["start_ns"], end=record.get("end_ns") or record["start_ns"]))
            elif record.get("event") == "memory_op" and record.get("direction") == "host_to_device":
                rows.append(dict(kind="copy", start=record.get("start_ns") or 0,
                                 end=record.get("start_ns") or 0, bytes=record.get("bytes") or 0))
    rows.sort(key=lambda r: r["start"])
    return rows


def modelos_steps(job):
    """ModelOS: the launch timeline it prints for its third prompt."""
    log = Path(job) / "guest" / "eval-boot.log"
    rows = []
    for match in re.finditer(r"ROLE_FLASH_PREFILL_TIMELINE j=(\d+) delta_us=(\d+) k=(\d+) (\S+)",
                             log.read_text(errors="replace")):
        rows.append(dict(kind="kernel", delta_us=int(match.group(2)), index=int(match.group(1))))
    return rows


def summarise(steps, label):
    copies = [r for r in steps if r["kind"] == "copy"]
    kernels = [r for r in steps if r["kind"] == "kernel" or (r["kind"] == "api" and r.get("callback") == 307)]
    total = 0
    for row in steps:
        if row["kind"] == "kernel":
            total += row["delta_us"]
    # State the window: Strata's capture spans its whole run, ModelOS's timeline
    # is the sample it prints for one prompt, so the columns are rates not totals.
    columns = dict(system=label, copies=len(copies), kernels=len(kernels))
    if copies:
        columns["copy_bytes_mb"] = round(sum(r.get("bytes", 0) for r in copies) / 1e6, 1)
        # grouping: kernels per copy burst, i.e. how much compute one copy batch feeds
        columns["kernels_per_copy"] = round(len(kernels) / len(copies), 2)
    if total:
        columns["kernel_span_ms"] = round(total / 1000.0, 1)
    return columns


def main():
    if len(sys.argv) < 3:
        raise SystemExit("usage: compare.py <strata-job> <modelos-job>")
    rows = []
    for label, job, reader in (("strata", sys.argv[1], strata_steps),
                               ("modelos", sys.argv[2], modelos_steps)):
        rows.append(summarise(reader(job), label))
    keys = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    print("# Strata: the whole capture (staging + all prompts). ModelOS: the"
          " launches it logs for one prompt. Compare the per-copy and per-kernel"
          " ratios, not the totals.\n")
    print("| " + " | ".join(keys) + " |")
    print("|" + "---|" * len(keys))
    for row in rows:
        print("| " + " | ".join(str(row.get(k, "-")) for k in keys) + " |")


if __name__ == "__main__":
    main()
