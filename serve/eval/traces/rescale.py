#!/usr/bin/env python3
"""Freeze a capacity-relative rate from a separately measured stock capacity.

Does not discover capacity, dispatch requests, change lengths or attach gates.
Use the SAME baseline capacity per scene for every compared engine.
"""

import argparse
import hashlib
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--capacity-rps", type=float, required=True)
    p.add_argument("--load", type=float, default=0.5)
    p.add_argument(
        "--capacity-evidence",
        required=True,
        help="Path/identifier of stock saturation measurement",
    )
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.capacity_rps <= 0 or a.load <= 0:
        raise ValueError("Positive rate/load required")
    rows = [json.loads(line) for line in a.source.open() if line.strip()]
    if len(rows) < 2 or rows[-1]["arrival_ns"] <= rows[0]["arrival_ns"]:
        raise ValueError("At least two arrivals and a positive interval required")
    before = (rows[-1]["arrival_ns"] - rows[0]["arrival_ns"]) / 1e9
    target = (len(rows) - 1) / (a.capacity_rps * a.load)
    factor = target / before
    origin = rows[0]["arrival_ns"]
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("x") as f:
        for row in rows:
            row["arrival_ns"] = round((row["arrival_ns"] - origin) * factor)
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    a.output.with_suffix(".scale.json").write_text(
        json.dumps(
            dict(
                source=str(a.source),
                source_sha256=hashlib.sha256(a.source.read_bytes()).hexdigest(),
                output_sha256=hashlib.sha256(a.output.read_bytes()).hexdigest(),
                capacity_rps=a.capacity_rps,
                load=a.load,
                capacity_evidence=a.capacity_evidence,
                target_interval_rps=a.capacity_rps * a.load,
                time_multiplier=factor,
                method="constant time dilation, preserves gap ratios; not TraceUpscaler implementation",
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
