"""Render recorded RQ1 policy/fixed-share sweeps; missing receipts stay gaps.

Run with a Python environment that already has Matplotlib:
    python -m eval.bench.rq1_plot --output /path/to/derived-figures
The JSON export keeps the source jobs and per-model attainment counts.
"""
import argparse
import json
import math
from pathlib import Path

from eval.bench import bench


SYSTEMS = {"modelos": "Budget policy", "fixed-modelos": "Equal fixed shares"}
SWEEPS = {
    "count": [(n, f"count-{n}") for n in (2, 4, 6, 8, 12, 16)],
    "rate": [(.125, "rate-0_125"), (.25, "rate-0_25"), (.5, "count-8"),
             (1, "rate-1"), (2, "rate-2"), (4, "rate-4")],
    "slo": [(1, "count-8"), (.5, "slo-0_5"), (.3, "slo-0_3")],
}
# Rate 0.5 and scale 1.0 are the original count-eight point, not extra runs.


def measurements(row):
    """Use the same numeric receipt lookup as the existing bench reports."""
    fields = {
        "attainment": "scaled_slo.attainment",
        "models_at_90pct": "scaled_slo.models_at_90pct",
        "models": "scaled_slo.models", "requests": "requests", "complete": "complete",
    }
    values = {key: bench.value_any(row, [path]) for key, path in fields.items()}
    return values if all(value is not None for value in values.values()) else None


def collect(rows, invalid=()):
    """Newest measured receipt per scene, including measured failed runs.

    Append order can include recovered old jobs. Startup failures without
    scaled-SLO fields are attempts, not a zero-attainment measurement.
    """
    cases = {f"rq1-{point}-{system}" for sweep in SWEEPS.values()
             for _, point in sweep for system in SYSTEMS}
    latest, measured = {}, {}
    for row in sorted(rows, key=lambda value: str(value.get("date") or "")):
        paths = row.get("raw_data") or []
        if any(str(path).split("/jobs/")[-1].split("/")[0] in invalid for path in paths):
            continue
        names = [row.get("case"), (row.get("bench") or {}).get("experiment")]
        names += [name.removeprefix("bench-") for name in names if isinstance(name, str)]
        for case in set(name for name in names if name in cases):
            latest[case] = row
            values = measurements(row)
            if values is not None:
                measured[case] = (row, values)
    result = {"boundary": (
        "Latest indexed non-invalid measured receipts, including historical or failed runs. "
        "SLO attainment counts all offered requests against their model's scaled targets. "
        "Missing measurements are gaps, not zeroes. No capacity or current-build qualification "
        "is inferred: capacity requires all participating models at 90%. "
        "This renders the ModelOS policy/fixed-share controls, not the other RQ1 baselines."),
        "sweeps": {}}
    for sweep, points in SWEEPS.items():
        result["sweeps"][sweep] = {}
        for system in SYSTEMS:
            series = []
            for x, point in points:
                case = f"rq1-{point}-{system}"
                attempt = latest.get(case)
                record = {"x": x, "case": case, "measurement": None,
                          "latest_attempt": None if attempt is None else {
                              "date": attempt.get("date"), "raw_data": attempt.get("raw_data", []),
                              "pass_": attempt.get("pass_")}}
                if case in measured:
                    row, values = measured[case]
                    record["measurement"] = dict(values, date=row.get("date"),
                        raw_data=row.get("raw_data", []), pass_=row.get("pass_"),
                        newer_attempt_without_measurement=attempt is not row)
                series.append(record)
            result["sweeps"][sweep][system] = series
    return result


def render(document, output):
    """Matplotlib draws finite observations; NaNs break missing intervals."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    labels = {"count": "Number of models", "rate": "Requests / second / model",
              "slo": "SLO target scale (smaller is tighter)"}
    missing = 0
    for ax, (sweep, series) in zip(axes, document["sweeps"].items()):
        for (system, points), marker in zip(series.items(), ("o", "s")):
            x = [point["x"] for point in points]
            y = [math.nan if point["measurement"] is None else
                 point["measurement"]["attainment"] * 100 for point in points]
            missing += sum(math.isnan(value) for value in y)
            ax.plot(x, y, marker=marker, label=SYSTEMS[system])
        ax.set(xlabel=labels[sweep], ylim=(0, 100))
        ax.grid(alpha=.25)
        ax.set_xticks(x)
        if sweep == "rate":
            ax.set_xscale("log", base=2)
            # A wholly unmeasured series has no finite data limits. Keep
            # its prescribed positive rate domain even when every y is NaN.
            ax.set_xlim(min(x) / 1.1, max(x) * 1.1)
            ax.set_xticks(x, [str(value) for value in x])
        ax.axhline(90, color="0.5", linestyle=":", linewidth=1)
    axes[0].set_ylabel("SLO attainment (% of offered requests)")
    axes[0].legend()
    figure.suptitle("Recorded RQ1 receipts: budget policy and fixed shares")
    figure.text(.5, .01, f"Missing measurements: {missing} panel points. Historical/failed receipts included; no capacity estimate.",
                ha="center", fontsize=8)
    figure.tight_layout(rect=(0, .06, 1, .94))
    for extension in ("svg", "pdf", "png"):
        figure.savefig(output / f"rq1-budget.{extension}", dpi=160)
    plt.close(figure)
    (output / "rq1-budget.json").write_text(json.dumps(document, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=bench.ROOT / "results/index.jsonl")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.index.read_text().split("\n") if line.strip()]
    render(collect(rows, bench.invalid_jobs()), args.output)


if __name__ == "__main__":
    main()
