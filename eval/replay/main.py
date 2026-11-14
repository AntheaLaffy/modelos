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

from eval.replay import replay


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("job", help="a retained job directory")
    parser.add_argument("--log", default="guest/eval-boot.log",
                        help="the owner's serial log within the job")
    parser.add_argument("--observed", default="requests-observed.jsonl",
                        help="the request rows the GPU produced within the job")
    parser.add_argument("--fit", action="append", default=[], metavar="JOB",
                        help="fit the cost table from this job too (repeatable); "
                             "with it the replayed job is held out and its residual "
                             "is a prediction rather than the fit's own")
    parser.add_argument("--json", action="store_true", help="print the replay as JSON")
    args = parser.parse_args(argv)

    from pathlib import Path
    root = Path(args.job)
    fit_logs = []
    for name in args.fit:
        other = Path(name)
        log = other / args.log
        if not log.is_file() and (other / "modelos" / Path(args.log).name).is_file():
            log = other / "modelos" / Path(args.log).name
        rows = other / args.observed
        fit_logs.append((log, rows if rows.is_file() else None))
    result = replay.job(root / args.log, root / args.observed, fit_logs)
    if args.json:
        print(json.dumps(result, indent=1, default=str))
        return 0
    # Pairing needs the job's own observed rows. A witness scene scores itself
    # and writes none, so a replay of it still reports its table and its own
    # predictions; only the ratio column is absent.
    if not result["paired"]:
        print(f"{root.name}: {result['requests']} recorded requests, no observed "
              f"request times to pair them with",
              file=sys.stderr if not result["patchpoints"] else sys.stdout)
    else:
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
    # A linear rule predicts inside the x range it was fitted on. Past it the
    # slope is an extrapolation and the ratio is a different claim, so name the
    # requests that leave the range instead of leaving it to be discovered.
    outside = [row for row in result["paired"] if row.get("extrapolated_share")]
    if outside:
        worst = max(row["extrapolated_share"][1] for row in outside)
        print(f"\n{len(outside)} request(s) route a CPU share outside the fitted range"
              f" (up to {worst:.3f}); a rule predicts inside its range only",
              flush=True)
    # A phase the table could not fit is a prediction gap, and saying so is the
    # point of the table: a reader must not take a constant for a measurement.
    constants = sorted(name for name, entry in result["cost_table"].items()
                       if entry.get("kind") == "constant")
    if constants:
        print(f"\nconstant, not token- or row-dependent: {', '.join(constants)}")
    # The guest's own paired records: one interval per (Step, publication,
    # wait). The point whose wait fences the Program's output is the kernel; the
    # rest are the owner's handshake around it, so they are summed separately
    # rather than as one "device cost".
    patch_table = result.get("patchpoints") or {}
    if patch_table:
        by_rows = {}
        for name, entry in patch_table.items():
            kind, rows, point = name.split(":")
            by_rows.setdefault(int(rows), []).append((int(point), entry))
        print(f"\npaired device records: {result['patchpoints_unobserved']} unobserved")
        print(f"{'rows':>5}{'points':>8}{'fenced':>12}{'handshake':>13}")
        for rows in sorted(by_rows):
            points = by_rows[rows]
            # The fenced point carries the Program's duration: on every
            # recorded Step it is the only point whose median is above 100 us,
            # the rest being a few microseconds each.
            fenced = max(points, key=lambda item: item[1].get("median_ns") or 0)
            handshake = sum(entry.get("median_ns") or 0 for point, entry in points
                            if point != fenced[0])
            print(f"{rows:>5}{len(points):>8}{fenced[1]['median_ns'] / 1e6:>11.3f}ms"
                  f"{handshake / 1e6:>12.3f}ms")
        # What the table covers of one decode window is the number a policy
        # change can move: the points sum to a few ms while the window is
        # ~143 ms, and the rest is the device executing between them. Saying so
        # keeps the table from reading as the window's whole cost.
        print("\nthe points are the device's own intervals - its waiting for the"
              " host; a decode\nwindow costs more than their sum, because the"
              " device executes between them and\nnothing here covers that time")
    # The execution between the points is the first input a cost table needs: a
    # policy that shortens a wait changes the Step without changing any point's
    # duration, so the table alone cannot rank it.
    execution = result.get("execution") or []
    if execution:
        print(f"\n{'prompt':>7}{'windows':>9}{'span':>10}{'waiting':>10}{'exec':>10}{'of span':>9}")
        for index, row in enumerate(execution, 1):
            fraction = row["execution_fraction"]
            print(f"{index:>7}{row['windows']:>9}{row['span_ns'] / 1e6:>9.1f}ms"
                  f"{row['waiting_ns'] / 1e6:>9.1f}ms{row['execution_ns'] / 1e6:>9.1f}ms"
                  f"{'-' if fraction is None else format(100 * fraction, '.0f') + '%':>9}")
        print("span is first point start to last point end; the owner's poll"
              " sits outside it too")
    return 0


if __name__ == "__main__":
    sys.exit(main())