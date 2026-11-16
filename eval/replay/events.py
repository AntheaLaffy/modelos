"""The owner's Step and request events, read from a job's serial log.

The owner already writes one line per request and per decode window, carrying
everything a Step costs, and one line per Program with its launches and ns.
That IS the recorded event log `docs/design.md` line 71 describes; it was
written for humans to read and never read back. This module reads it back.

A line is `ROLE_FLASH_<KIND> k=v k=v ...`. Values are integers; a value the
producer did not measure is absent, never zero, exactly as profile.h keeps
unmeasured fields out of its bitmask. Nothing here invents a field.
"""

import re

# The prompt path publishes its costs under two kinds, one per chunk phase, and
# the design's cost table needs them as one record. A kind here is the text
# after `ROLE_FLASH_`, which is what parse_line returns.
_PROMPT = "PROMPT"
_PREFILL_TIME = "PREFILL_TIME"
_PREFILL_STAGES = "PREFILL_STAGES"
_DECODE = "DECODE"
_FIRST = "FIRST"
# The speculation line says how many tokens a request's windows actually
# emitted, which is what a per-token time divides by: the decode line's `rows`
# is the sequence count a window writes, and a speculative window emits several
# tokens per row, so dividing by rows overprices a token by the accept length.
_SPECULATION = "SPECULATION"
# One paired device record per (Step, publication, wait); see `patchpoints`.
# `ROLE_FLASH_PATCHPOINTS` (plural) is the owner's own total line for these.
_PATCHPOINT = "PATCHPOINT"

# A value is one integer or a space-separated list of them (`tokens=248045 846 198`).
# Symbolic values (`policy=strata`) are kept as text, because a cost table keys on
# a numeric field and a reader asking for one must not see a guessed number.
# A boot line begins `t=<ns> ` (the guest's own stamp since entry) and then
# the role line; a log from before the stamps has no prefix, so both parse.
_LINE = re.compile(r"^(?:t=\d+ )?ROLE_FLASH_([A-Z_]+) (.*)$")
_PAIR = re.compile(r"([a-z_]+)=(\S+(?: -?\d+)*)")


def parse_line(text):
    """(kind, {field: int}) for a Flash line, else None. Unknown kinds are kept:
    a downstream reader that needs one decides, rather than the parser dropping it."""
    match = _LINE.match(text.strip())
    if not match:
        return None
    fields = {}
    for key, value in _PAIR.findall(match.group(2)):
        try:
            fields[key] = int(value)
        except ValueError:
            parts = value.split()
            if all(_is_int(part) for part in parts):
                fields[key] = tuple(int(part) for part in parts)
            else:
                fields[key] = value
    return match.group(1), fields


def _is_int(text):
    return text.lstrip("-").isdigit()


def read(path):
    """Every parsed line of a serial log, in order, as (kind, fields)."""
    with open(path, "r", errors="replace") as log:
        for text in log:
            parsed = parse_line(text)
            if parsed:
                yield parsed


def requests(path):
    """One record per request, keyed by the order the owner served them.

    The prompt lines carry no request id (the guest has one client at a time in
    the scenes this reads), so they are grouped by their own sequence: a
    `PROMPT` opens a request and the following `PREFILL_TIME` and
    `PREFILL_STAGES` belong to it. `FIRST` and `DECODE` for a later window
    have no id either, so they attach to the most recent request, which is what
    a single-client scene produces. A multi-client scene must be read with
    `by_windows` and its own attribution.
    """
    order = []
    current = None
    for kind, fields in read(path):
        if kind == _PROMPT:
            current = {"prompt": fields, "prefill": {}, "stages": {},
                       "first": {}, "speculation": {}, "decode": []}
            order.append(current)
        elif kind == _PREFILL_TIME:
            if current is not None:
                current["prefill"].update(fields)
        elif kind == _PREFILL_STAGES:
            if current is not None:
                current["stages"].update(fields)
        elif kind == _FIRST:
            if current is not None:
                current["first"] = fields
        elif kind == _SPECULATION:
            if current is not None:
                current["speculation"].update(fields)
        elif kind == _DECODE:
            if current is not None:
                current["decode"].append(fields)
    return order


def patchpoints(path):
    """Every paired device record, as (step, kind, rows, point, duration_ns or None).

    `ROLE_FLASH_PATCHPOINT` is written once per (Step, publication, wait) after
    the Step's full Program fence, so each line is one interval the device
    itself stamped: `start_ns` when the producer published, `end_ns` when the
    consumer observed it. A line with `valid=0` is the owner saying it could
    not observe the pair; it is yielded with a duration of None rather than
    dropped, so a table can name a gap instead of averaging over it.

    `point` is the wait's index within the Step's template, and two points of
    one Step measure different things: the wait at the point the Program's
    output is fenced scales with rows, the rest are the owner's own handshake.
    `rows` is the Step's row count, which is what a kernel's cost scales with.
    """
    for kind, fields in read(path):
        if kind != _PATCHPOINT:
            continue
        start, end = fields.get("start_ns"), fields.get("end_ns")
        duration = end - start if isinstance(start, int) and isinstance(end, int) else None
        yield (fields.get("step"), fields.get("kind"), fields.get("rows"),
               fields.get("point"), duration if fields.get("valid") == 1 else None)


def execution(path):
    """Per request, the time the device executes between patch points.

    A patch point is one interval the device stamps between a producer's
    publication and a consumer's observation, so its length is the device
    *waiting for the host*, not working. The complement carries the work: from
    one point's end to the next one's start the device executes, and a table
    fitted only from point durations cannot see it. It is the first input a
    cost table needs, because a policy that shortens a wait changes the Step
    without changing any point's duration.

    Records attach to a request the way `requests` attaches its lines: by the
    order the owner served them. A Step's `step` ordinal is a running count
    across the whole log, and a `DECODE` line's `windows` says how many Steps
    that request owns, so the ordinals split at the cumulative window count. A
    multi-client scene needs its own attribution.
    """
    by_step = {}
    for kind, fields in read(path):
        if kind != _PATCHPOINT:
            continue
        step = fields.get("step")
        start, end = fields.get("start_ns"), fields.get("end_ns")
        if not isinstance(step, int) or not isinstance(start, int) or not isinstance(end, int):
            continue
        by_step.setdefault(step, []).append((start, end))
    records = requests(path)
    out = []
    index = 0
    for record in records:
        windows = sum(window.get("windows") or 1 for window in record["decode"])
        span = total = 0
        for _ in range(windows):
            one = by_step.get(index)
            index += 1
            if one:
                span += max(end for _, end in one) - min(start for start, _ in one)
                total += sum(end - start for start, end in one)
        out.append({"count": record["prompt"].get("count"), "windows": windows,
                    "span_ns": span, "waiting_ns": total,
                    "execution_ns": span - total,
                    # The fraction of the recorded span spent executing. The
                    # span is not the Step's whole wall time: the owner's poll
                    # sits outside the first and last point as well.
                    "execution_fraction": (span - total) / span if span else None})
    return out
