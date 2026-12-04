"""Render recorded RQ1 policy/fixed-share sweeps; missing receipts stay gaps.

Run with a Python environment that already has Matplotlib:
    python -m eval.bench.rq1_plot --output /path/to/derived-figures
The JSON export keeps the original commits, jobs, reports and SLO counts.
"""
import argparse
import json
import math
from pathlib import Path

from eval.bench import paper_summary as paper


SYSTEMS = {"modelos": "Budget policy", "fixed-modelos": "Equal fixed shares"}
SWEEPS = {
    "count": [(n, f"count-{n}") for n in (2, 4, 6, 8, 12, 16)],
    "rate": [(.125, "rate-0_125"), (.25, "rate-0_25"), (.5, "count-8"),
             (1, "rate-1"), (2, "rate-2"), (4, "rate-4")],
    "slo": [(1, "count-8"), (.5, "slo-0_5"), (.3, "slo-0_3")],
}
# Rate 0.5 and scale 1.0 are the original count-eight point, not extra runs.


def collect(records):
    """Use committed figure receipts and the summary's original-job ordering."""
    result = {"boundary": (
        "Latest committed measured receipts, including historical or failed runs. "
        "SLO attainment counts all offered requests against their model's scaled targets. "
        "Missing measurements are gaps, not zeroes. No capacity estimate is inferred. "
        "This renders the ModelOS policy/fixed-share controls, not the other RQ1 baselines."),
        "receipts": [r for r in records if r.get("part") == "RQ1"], "sweeps": {}}
    for sweep, points in SWEEPS.items():
        result["sweeps"][sweep] = {}
        for system in SYSTEMS:
            series = []
            for x, point in points:
                case = f"rq1-{point}-{system}"
                candidates = paper.choose(records, case, "slo_attainment", "value",
                                          "ours" if system == "modelos" else "baseline")
                series.append({"x": x, "case": case,
                    "measurement": max(candidates, key=paper.order) if candidates else None})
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
                 point["measurement"]["value"] * 100 for point in points]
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
    parser.add_argument("--root", type=Path, default=paper.ROOT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    records, _ = paper.collect(args.root)
    render(collect(records), args.output)


if __name__ == "__main__":
    main()
