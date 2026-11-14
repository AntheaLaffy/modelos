"""A cost table fitted from recorded events, and the replay that spends it.

`docs/design.md` line 71: "the owner loop is deterministic given its completion
events, so a recorded event log replays on a null GPU with a cost table". The
null GPU is this module: a device Op costs what the recording measured for that
Op, at this row count and byte count, with no device present.

A cost is fitted, never declared. Every fit reports its residual and its
sample count, and a phase with too few samples to fit a line is a constant with
its spread named -- so a replay says which of its numbers are predictions and
which are the recording's own median.
"""

import statistics

# A phase fitted on fewer samples than this is reported as a constant, because a
# slope through two points is an interpolation, not a measurement.
MIN_SLOPE_SAMPLES = 4
# A slope is only reported when it explains at least this much of the variance.
# Below it the phase is dominated by something the fit does not model (a copy
# engine's contention, a host wait), and saying "linear in rows" would mislead.
MIN_R_SQUARED = 0.5


def _line(xs, ys):
    """Least squares y = a + b*x, plus R^2; None when x does not vary."""
    n = len(xs)
    if n < 2:
        return None
    mean_x, mean_y = statistics.fmean(xs), statistics.fmean(ys)
    spread = sum((x - mean_x) ** 2 for x in xs)
    if spread == 0:
        return None
    slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / spread
    intercept = mean_y - slope * mean_x
    residual = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
    total = sum((y - mean_y) ** 2 for y in ys)
    r_squared = 1 - residual / total if total else 1.0
    return slope, intercept, r_squared


def fit(samples):
    """Fit one phase from [(x, ns)]. Returns the table entry it can support.

    `x` is whatever the phase scales with for this caller -- rows for a kernel,
    bytes for a copy. The entry always carries its samples and, when a line
    holds, its slope and R^2, so a reader can judge the prediction.
    """
    samples = [(float(x), float(ns)) for x, ns in samples]
    if not samples:
        return {"samples": 0, "median_ns": None, "spread_ns": None, "kind": "unmeasured"}
    values = [ns for _, ns in samples]
    entry = {"samples": len(samples), "median_ns": statistics.median(values),
             # The x range the fit saw. A linear rule predicts inside it; past
             # it the slope is an extrapolation, which is a different claim.
             # Measured on three recorded cpu_share deployments: within range a
             # held-out job's per-token ratio is 0.995 to 1.025, and the
             # extreme job predicted from a narrow fit is 0.713.
             "x_min": min(x for x, _ in samples), "x_max": max(x for x, _ in samples)}
    if len(samples) > 1:
        entry["spread_ns"] = max(values) - min(values)
    if len(samples) >= MIN_SLOPE_SAMPLES:
        line = _line([x for x, _ in samples], values)
        if line and line[2] >= MIN_R_SQUARED:
            slope, intercept, r_squared = line
            entry.update(slope_ns_per_unit=slope, intercept_ns=intercept, r_squared=r_squared,
                         kind="linear")
            return entry
    # No line holds: the phase is a constant at its median, and the spread says
    # how much of the recording that constant would mispredict.
    entry["kind"] = "constant"
    if entry.get("spread_ns"):
        entry["median_ns_min"] = min(values)
        entry["median_ns_max"] = max(values)
    return entry


def predict(entry, x):
    """The table's cost of one Op. A constant returns its median regardless of x,
    and an unmeasured phase returns None, never zero."""
    if entry.get("kind") == "linear":
        return entry["intercept_ns"] + entry["slope_ns_per_unit"] * x
    if entry.get("median_ns") is not None:
        return entry["median_ns"]
    return None