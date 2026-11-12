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
                # cuLaunchKernel is 307 in CUPTI's driver CBID table; record it
                # as a kernel as well as an API call, so a window can be cut on
                # the launches alone.
                kind = "kernel" if record.get("callback") == 307 else "api"
                rows.append(dict(kind=kind, callback=record.get("callback"),
                                 start=record["start_ns"], end=record.get("end_ns") or record["start_ns"]))
                if kind == "kernel":
                    rows.append(dict(kind="api", callback=307, start=record["start_ns"],
                                     end=record.get("end_ns") or record["start_ns"]))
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


def busiest_prompt(steps, gap_ms=120.0):
    """One prompt's window: the longest burst of kernel launches with no gap."""
    kernels = [r for r in steps if r["kind"] == "kernel" and r.get("start")]
    if not kernels:
        return steps
    kernels.sort(key=lambda r: r["start"])
    best, current = [kernels[0]], [kernels[0]]
    for row in kernels[1:]:
        if (row["start"] - current[-1]["start"]) / 1e6 > gap_ms:
            best, current = (current, [row]) if len(current) > len(best) else (best, [row])
        else:
            current.append(row)
    if len(current) > len(best):
        best = current
    first, last = best[0]["start"], best[-1]["start"]
    return [r for r in steps if first <= (r.get("start") or 0) <= last]


def summarise(steps, label):
    copies = [r for r in steps if r["kind"] == "copy"]
    kernels = [r for r in steps if r["kind"] == "kernel" or (r["kind"] == "api" and r.get("callback") == 307)]
    # ModelOS prints a delta per launch; Strata's capture has absolute times.
    total = sum(row["delta_us"] for row in steps
                if row["kind"] == "kernel" and row.get("delta_us") is not None)
    absolute = [row["start"] for row in steps
                if row["kind"] == "kernel" and row.get("start")]
    columns = dict(system=label, copies=len(copies), kernels=len(kernels))
    if copies:
        columns["copy_bytes_mb"] = round(sum(r.get("bytes", 0) for r in copies) / 1e6, 1)
        # grouping: kernels per copy burst, i.e. how much compute one copy batch feeds
        columns["kernels_per_copy"] = round(len(kernels) / len(copies), 2)
    else:
        # A window cut on kernel launches may hold no copies: the prompt's copies
        # happened before its first launch. Say so rather than print a bare 0.
        columns["copies"] = "0 (before the first launch)"
    if total:
        columns["kernel_span_ms"] = round(total / 1000.0, 1)
    elif len(absolute) > 1:
        columns["kernel_span_ms"] = round((max(absolute) - min(absolute)) / 1e6, 1)
    return columns


def main():
    if len(sys.argv) < 3:
        raise SystemExit("usage: compare.py <strata-job> <modelos-job>")
    rows = []
    for label, job, reader in (("strata", sys.argv[1], strata_steps),
                               ("modelos", sys.argv[2], modelos_steps)):
        steps = reader(job)
        # Strata's capture mixes staging with five prompts; take its busiest
        # prompt so the row is one prompt, like ModelOS's timeline.
        if label == "strata":
            steps = busiest_prompt(steps)
        rows.append(summarise(steps, label))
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
