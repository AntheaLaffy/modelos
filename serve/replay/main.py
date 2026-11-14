#!/usr/bin/env python3
"""Replay a recorded Flash job on a null GPU, and rank a policy by the same table.

    modelos replay <job directory>
    modelos replay <job directory> --json

The job directory holds the owner's serial log (`guest/eval-boot.log`) and the
request rows the GPU produced (`requests-observed.jsonl`). The replay replaces
every device Op with the cost table's price for it, so what it reports is what
the recording says the Op costs at this row and byte count, with no device.
"""

import argparse
import json
import sys

from serve.replay import replay


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("job", help="a retained job directory")
    parser.add_argument("--log", default="guest/eval-boot.log",
                        help="the owner's serial log within the job")
    parser.add_argument("--observed", default="requests-observed.jsonl",
                        help="the request rows the GPU produced within the job")
    parser.add_argument("--json", action="store_true", help="print the replay as JSON")
    args = parser.parse_args(argv)

    from pathlib import Path
    root = Path(args.job)
    result = replay.job(root / args.log, root / args.observed)
    if args.json:
        print(json.dumps(result, indent=1, default=str))
        return 0
    if not result["paired"]:
        print(f"{root}: no comparable request (the log carries no prompt line)")
        return 1
    print(f"{root.name}: {result['requests']} recorded requests, "
          f"{len(result['cost_table'])} priced phases")
    print(f"{'case':<12}{'first pred':>12}{'first obs':>11}{'ratio':>7}"
          f"{'tok pred':>11}{'tok obs':>9}{'ratio':>7}")
    for row in result["paired"]:
        def ms(value):
            return "-" if value is None else f"{value / 1e6:.1f}"
        def ratio(value):
            return "-" if value is None else f"{value:.2f}"
        print(f"{row['case']:<12}{ms(row.get('first_ns')):>12}"
              f"{ms(row.get('observed_first_ns')):>11}{ratio(row.get('first_ratio')):>7}"
              f"{ms(row.get('per_token_ns')):>11}{ms(row.get('observed_per_token_ns')):>9}"
              f"{ratio(row.get('per_token_ratio')):>7}")
    # A phase the table could not fit is a prediction gap, and saying so is the
    # point of the table: a reader must not take a constant for a measurement.
    constants = sorted(name for name, entry in result["cost_table"].items()
                       if entry.get("kind") == "constant")
    if constants:
        print(f"\nconstant, not token- or row-dependent: {', '.join(constants)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())