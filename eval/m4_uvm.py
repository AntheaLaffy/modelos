#!/usr/bin/env python3
"""Motivation M4 runner (docs/osdi/experiments.md, quotes 446, 447).

Builds eval/m4_uvm.cu with the vendor toolkit and runs it on Linux with the
NVIDIA driver (the baseline guest, as the other baselines run), for several
sizes and repeats, and writes a receipt directory: the raw JSON lines, the
toolkit and driver versions, and a summary of each mode's median time and
effective GB/s. It measures the vendor stack only; nothing here runs on ModelOS.
"""
import argparse
import json
import statistics
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODES = ("fault_migrate_ms", "prefetch_hint_ms", "pinned_copy_ms", "resident_read_ms")


def summarize(rows):
    by_size = {}
    for row in rows:
        by_size.setdefault(row["mib"], []).append(row)
    out = []
    for mib, group in sorted(by_size.items()):
        entry = {"mib": mib, "repeats": len(group)}
        for mode in MODES:
            ms = statistics.median(r[mode] for r in group)
            entry[mode] = ms
            entry[mode.replace("_ms", "_gbps")] = (mib * 2**20 / 1e9) / (ms / 1e3) if ms else None
        out.append(entry)
    return out


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--nvcc", default="nvcc")
    a.add_argument("--sizes", default="256,1024,4096", help="MiB, comma-separated")
    a.add_argument("--repeats", type=int, default=5)
    args = a.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    binary = args.out / "m4_uvm"
    subprocess.run([args.nvcc, "-O2", "-o", str(binary), str(HERE / "m4_uvm.cu")], check=True)
    versions = dict(
        nvcc=subprocess.run([args.nvcc, "--version"], capture_output=True, text=True).stdout.strip().splitlines()[-1],
        driver=subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                              capture_output=True, text=True).stdout.strip())
    rows = []
    with (args.out / "raw.jsonl").open("w") as raw:
        for _ in range(args.repeats):
            done = subprocess.run([str(binary), *args.sizes.split(",")], capture_output=True, text=True, check=True)
            for line in done.stdout.splitlines():
                raw.write(line + "\n")
                rows.append(json.loads(line))
    result = dict(versions=versions, summary=summarize(rows),
                  boundary="Linux with the NVIDIA driver; unified memory first touched on the host, then read once on the GPU; "
                           "times are cudaEvent intervals from the first GPU access or copy to the end of one full read")
    (args.out / "m4-uvm.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result["summary"], indent=1))


if __name__ == "__main__":
    main()
