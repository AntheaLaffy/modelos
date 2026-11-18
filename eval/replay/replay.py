"""Replay a recorded Flash job on a null GPU and predict its request times.

The recording is the owner's own serial log (see `events`), which carries one
line per request with every prompt phase, one per decode window, and one per
Program. The replay walks the same requests in the same order and, instead of
submitting Ops, adds the cost table's price for each. The result is compared
against the job's `requests-observed.jsonl`, which is what the GPU produced.

What it predicts: first-token time (prompt phases plus the first decode
window) and per-token time (a decode window's cost over the tokens it
produced). What it does not: anything a policy changes about which kernels run,
so a policy that changes work, not order, is only ranked once the table is
refitted from a run of that policy.

A prediction is reported with the error it makes against the recording, so a
caller ranking two policies knows whether the difference it sees is larger than
the replay's own error.
"""

import json
from pathlib import Path

from eval.replay import cost, events

# A decode window's own duration, which spans its phases for the same reason the
# prompt's does: summing the phases overcounts the window by 1.29 to 1.38x on
# every recorded window (measured on this job, not assumed). The phases are kept
# for a table that wants to know WHERE a window's time went; the window is
# priced at `step_ns`, which is what the owner itself accumulates.
#
# `step_ns` on a decode line spans `windows` windows, so a window's cost is
# `step_ns / windows`. That per-window cost is what a policy can change, and it
# is nearly flat in rows (10.2 to 10.9 ms from 142 to 380 rows) while the CPU
# share of routed rows moves it: fitted over one 236-window deployment,
# per-window ms = 8.08 + 102.5 * (cpu_rows / routed), R^2 0.81. So `route`,
# which decides that share, is priced by a measured line and not by a guess.
DECODE_TOTAL = "step_ns"
# What a request's first token costs beyond its prompt: the observed time minus
# the prompt's recorded total. It is the request's own tail (the completion
# event reaching the client), not another phase, and it is fitted from the job.
FIRST_TAIL = "first_tail_ns"
# The share of routed rows served from CPU memory, which is the number `route`
# decides and the decode window's cost tracks. Recorded per window.
CPU_SHARE = "cpu_share"
# The paired device records: one interval per (Step, publication, wait), which
# is the only per-Op cost the guest itself stamps. Keyed "kind:rows:point" --
# two points of one Step measure different things, and a kernel's cost changes
# with rows. `step` is not part of the key: it identifies the observation, not
# the operation. `publication` is not either: it is the point's own index
# inside a publication, so (point) already names the wait.
PATCHPOINT = "patchpoint"
PATCHPOINT_KEY = "{}:{}:{}"
DECODE_PHASES = ("router_wait_ns", "expert_input_ns", "expert_cpu_ns", "ple_ns",
                 "commit_ns", "policy_ns", "metadata_ns", "poll_ns", "draft_ns",
                 "plan_ns", "device_ns")
# The prompt's own duration, and the one phase that runs INSIDE it.
#
# `profile.h` opens with "Elapsed CPU/owner/device intervals overlap; emit is
# nested in compose", and the prompt's line shows the same: `complete_wait_ns`
# equals `gpu_wait_ns` to within 1% on every recorded request (they are one
# interval reported at two points), and `total_ns` spans the whole prompt. So a
# replay that SUMS the phases overcounts a prompt by about 3x -- measured, not
# assumed: summing gave 3.2 to 4.1 s where the GPU took 0.87 to 1.42 s.
#
# The prompt is therefore priced at its recorded duration over its token count,
# and its phases are used only for what `total_ns` excludes: the PLE and draft
# work the stages line reports separately.
PROMPT_TOTAL = "total_ns"
PROMPT_INCLUDED = ("upload_ns", "post_ns", "complete_wait_ns", "cpu_work_ns",
                   "gpu_expert_ns")


def _cpu_share(window):
    """cpu_rows / routed for a window, or None when the line does not say.

    `routed` is the rows the router sent anywhere; `cpu_rows` those served from
    CPU memory. A line with no routing has no share, and 0 would be a claim.
    """
    routed = window.get("routed")
    cpu = window.get("cpu_rows")
    if isinstance(routed, int) and routed > 0 and isinstance(cpu, int):
        return cpu / routed
    return None


def prompt_ns(record):
    """The prompt's recorded duration, which is the one number that spans it.

    A phase line adds detail about what happened inside this interval; it is not
    a second interval, so it is never added to this one.
    """
    value = record.get("prefill", {}).get(PROMPT_TOTAL)
    return value if isinstance(value, int) else None


def observed(path):
    """The GPU's own request times, keyed by case id, from requests-observed.jsonl.

    A witness scene scores itself and writes no such file (bench/bench.py reads
    the run's `progress.json` instead), so a missing file is no observation
    rather than an error: the replay then reports its own predictions and the
    patchpoint table, and pairs nothing.
    """
    path = Path(path)
    if not path.is_file():
        return {}
    with path.open() as rows:
        return {row["case_id"]: row for row in map(json.loads, rows) if row.get("complete")}


def table(records, observed_rows=()):
    """Fit the cost table from recorded requests.

    A prompt phase is fitted against the request's input tokens and a decode
    phase against the decode window's rows, because those are what each scales
    with. A phase recorded once per request gives one sample per request.

    `observed_rows` are the job's own request times; they are used only for the
    first-token tail, which is defined as observed minus recorded and therefore
    needs both. Without them the tail is unmeasured, and the replay says so.
    """
    prompt_rows, decode_rows, tail_rows = [], [], []
    for record in records:
        tokens = record["prompt"].get("count")
        total = prompt_ns(record)
        if isinstance(tokens, int) and total is not None:
            prompt_rows.append((PROMPT_TOTAL, tokens, total))
        for window in record["decode"]:
            rows = window.get("rows")
            total = window.get(DECODE_TOTAL)
            windows = window.get("windows") or 1
            if isinstance(rows, int) and isinstance(total, int):
                # A window's cost, and the CPU share `route` sets for it.
                decode_rows.append((DECODE_TOTAL, 1.0, total / windows))
                share = _cpu_share(window)
                if share is not None:
                    decode_rows.append((CPU_SHARE, share, total / windows))
    for record, row in zip(records, observed_rows):
        tokens = record["prompt"].get("count")
        total = prompt_ns(record)
        if isinstance(tokens, int) and total is not None and row.get("ttft_ms") is not None:
            tail = row["ttft_ms"] * 1e6 - total
            if tail >= 0:
                tail_rows.append((FIRST_TAIL, tokens, tail))
    fitted = {}
    for name, x, ns in prompt_rows + decode_rows + tail_rows:
        fitted.setdefault(name, []).append((x, ns))
    return {name: cost.fit(samples) for name, samples in fitted.items()}


def patches(records):
    """Fit one cost per (kind, rows, point) from the guest's paired records.

    Each record is one interval the device stamped between a producer's
    publication and a consumer's observation, so the fit needs nothing the
    recording does not carry: no kernel names, no assumed completion spacing.

    The table is a dict keyed `kind:rows:point`, each entry `cost.fit`'s own
    shape. A record whose pair the owner could not observe has no duration; it
    is counted in `invalid` and never averaged, because an unobserved interval
    is a gap, and a table that cannot name a gap prices it at its neighbours'.
    """
    samples, invalid = {}, 0
    for _, kind, rows, point, duration in records:
        if kind is None or rows is None or point is None:
            continue
        if duration is None:
            invalid += 1
            continue
        samples.setdefault(PATCHPOINT_KEY.format(kind, rows, point), []).append((rows, duration))
    return {name: cost.fit(values) for name, values in samples.items()}, invalid


def replay(records, fitted):
    """Predict each recorded request's first-token and per-token time.

    The walk is the owner's: a request's prompt phases, then its first decode
    window for the first token, then every window's cost over its own tokens.
    """
    predicted = []
    for index, record in enumerate(records):
        tokens = record["prompt"].get("count") or 0
        unmeasured = []
        value = cost.predict(fitted.get(PROMPT_TOTAL, {}), tokens)
        first = 0.0
        if value is None:
            unmeasured.append(PROMPT_TOTAL)
        else:
            first = value
        windows = record["decode"]
        if not windows:
            predicted.append({"index": index, "input_tokens": tokens, "first_ns": None,
                              "per_token_ns": None, "unmeasured": unmeasured})
            continue
        # The first token arrives DURING the prompt's own interval, not after
        # it: on every recorded request here the observed first token is the
        # prompt's total plus 30 to 41 ms, and the prompt total already covers
        # the window that produced it. So a replay that adds the first decode
        # window's whole cost double-counts a window and overpredicts by about
        # the prompt itself -- 2.1 to 2.6x measured on this job. What follows
        # the prompt total is its short tail, which the table fits separately.
        tail = cost.predict(fitted.get(FIRST_TAIL, {}), tokens)
        if tail is None:
            unmeasured.append(FIRST_TAIL)
        else:
            first += tail
        # Per-token: each window's cost over the tokens it actually produced.
        # NOT over `rows`: `rows` is the sequence count a window writes, and a
        # speculative window emits several tokens per row -- measured on
        # bench-flash-full-r1-c1, 3.5 tokens per row on one request and 2.0 on
        # another, so a per-row denominator overprices a token by that factor
        # (ratios 0.72 to 0.89 against observed) where emitted tokens give 0.92
        # to 0.94. The speculation line is the count of what came out.
        emitted = record.get("speculation", {}).get("emitted")
        total_ns = 0.0
        total_tokens = 0
        for window in windows:
            # A report interval spans `windows` decode windows; the table prices
            # ONE window, so the interval costs windows times that.
            count = window.get("windows") or 1
            # A window is priced by the CPU share recorded for it when the table
            # fitted one, because that share is what a routing policy changes;
            # otherwise by the window's own constant cost.
            share = _cpu_share(window)
            entry = fitted.get(CPU_SHARE) if share is not None else None
            if entry and entry.get("kind") == "linear":
                value = cost.predict(entry, share)
            else:
                value = cost.predict(fitted.get(DECODE_TOTAL, {}), 0)
            if value is not None:
                total_ns += value * count
            total_tokens += window.get("rows") or 0
        # A request's windows share one emitted count, so it divides once:
        # `speculation.emitted` is the request's total, not a per-window figure.
        tokens_out = emitted if isinstance(emitted, int) and emitted else total_tokens
        # A share past the fitted range is an extrapolation, and saying which
        # request left the range is what keeps a ratio from reading as a
        # measurement: on the recorded deployments the same rule predicts a
        # held-out job at 0.995-1.025 inside the range and 0.713 past it.
        entry = fitted.get(CPU_SHARE) or {}
        share_out = None
        for window in windows:
            share = _cpu_share(window)
            if share is None or entry.get("x_min") is None:
                continue
            if share < entry["x_min"] or share > entry["x_max"]:
                share_out = (min(share, share_out[0]) if share_out else share,
                             max(share, share_out[1]) if share_out else share)
        predicted.append({"index": index, "input_tokens": tokens, "first_ns": first,
                          "per_token_ns": total_ns / tokens_out if tokens_out else None,
                          "unmeasured": unmeasured, "extrapolated_share": share_out})
    return predicted


def compare(predicted, observed):
    """Pair each prediction with the recording's own time, by request order.

    The recording's requests and the job's observed rows are both in the order
    the owner served them in a single-client scene; a multi-client scene needs
    the case id, which the serial line does not carry, so this pairs by order
    and the caller says which scene it read.
    """
    cases = list(observed.values())
    paired = []
    for index, item in enumerate(predicted):
        if index >= len(cases):
            break
        case = cases[index]
        row = dict(item, case=case["case_id"], input_tokens=case.get("input_tokens"))
        if item["first_ns"] is not None and case.get("ttft_ms") is not None:
            actual = case["ttft_ms"] * 1e6
            row["observed_first_ns"] = actual
            row["first_error"] = item["first_ns"] - actual
            row["first_ratio"] = item["first_ns"] / actual if actual else None
        if item["per_token_ns"] is not None and case.get("tpot_ms"):
            actual = case["tpot_ms"] * 1e6
            row["observed_per_token_ns"] = actual
            row["per_token_error"] = item["per_token_ns"] - actual
            row["per_token_ratio"] = item["per_token_ns"] / actual
        paired.append(row)
    return paired


def job(log, observed_path, fit_logs=()):
    """Read a job's serial log and its observed rows, and replay it.

    `fit_logs` are other runs whose records fit the cost table, in the shape
    `[(log path, observed rows path or None)]`. A table fitted on the job it
    replays cannot rank anything: every point sits on the line it was fitted
    from, so the residual is zero by construction and says only that the model
    has as many parameters as the run has cases. Ranking a policy change needs
    a table fitted on OTHER deployments, and then this job predicted.

    Measured on the three recorded `cpu_share` deployments (auto, fixed 450,
    off): a table fitted on the other two predicts the held-out job's
    per-token ratio at 0.995 and 1.025 when its share lies inside the fitted
    range, and at 0.713 when it does not. So the entry's `x_min`/`x_max` is
    reported with the prediction rather than left implicit.
    """
    records = events.requests(log)
    rows = observed(observed_path)
    if fit_logs:
        fit_records, fit_observed = [], []
        for fit_log, fit_observed_path in fit_logs:
            fit_records.extend(events.requests(fit_log))
            if fit_observed_path is not None:
                fit_observed.extend(observed(fit_observed_path).values())
        fitted = table(fit_records, fit_observed)
    else:
        fitted = table(records, list(rows.values()))
    predicted = replay(records, fitted)
    patch_table, unobserved = patches(events.patchpoints(log))
    # The execution between points is what a table fitted from durations alone
    # cannot price, and it is per request rather than per Op.
    execution = events.execution(log)
    # A graph run's own per-Round intervals: `prepared` to `fenced`, stamped by
    # the stages themselves. A run before the graph path printed Rounds has
    # none, and an empty list says so instead of a zero price.
    rounds = list(events.rounds(log))
    return {"log": str(log), "requests": len(records), "cost_table": fitted,
            "patchpoints": patch_table, "patchpoints_unobserved": unobserved,
            "execution": execution, "rounds": rounds,
            "replay": predicted, "paired": compare(predicted, rows)}