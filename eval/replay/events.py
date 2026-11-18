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
# A line is `ROLE_<ROLE>_<KIND>`, where the role names the format the run
# booted and not the model: an Image's graph stages print `ROLE_GRAPH_*`
# (`5a9b9673`, `4d5391d3`), the older Flash Stages `ROLE_FLASH_*`. The role is
# returned with the kind so a reader that knows one grammar can say so rather
# than silently matching nothing: `read` yields (role, kind, fields).
_LINE = re.compile(r"^(?:t=(?P<stamp>[0-9a-fA-F]+) )?ROLE_([A-Z]+)_([A-Z_]+) (.*)$")
_PAIR = re.compile(r"([a-z_]+)=(\S+(?: -?\d+)*)")


def parse_line(text):
    """(role, kind, {field: int}) for a role line, else None. Unknown kinds are
    kept: a downstream reader that needs one decides, rather than the parser
    dropping it. The role is part of the answer because two formats' stages
    share kind names neither guarantees."""
    match = _LINE.match(text.strip())
    if not match:
        return None
    fields = {}
    if match.group("stamp"):
        fields["stamp"] = _number(match.group("stamp"))
    # A graph line puts its record's own name before the fields
    # (`ROLE_GRAPH_ROUND fenced serial=1 t=...`); the older flash lines have
    # no such word, so its absence is not an error.
    body = match.group(4)
    word = body.split(" ", 1)[0]
    if word and "=" not in word:
        fields["record"] = word
    for key, value in _PAIR.findall(body):
        number = _number(value)
        if number is not None:
            fields[key] = number
            continue
        parts = value.split()
        numbers = [_number(part) for part in parts]
        fields[key] = tuple(numbers) if all(n is not None for n in numbers) else value
    return match.group(2), match.group(3), fields


def _number(text):
    """The integer a field prints, or None if it is not one.

    The two grammars print numbers differently and a reader must not guess
    between them. The older Flash stages print decimal (`copies=147`). The
    graph stages print every value with a fixed 16-digit zero-padded hex field
    and no `0x` (`t=00000005831f1e6f`, `template=0000000000000002`), because
    they write through `put_hex` straight to the serial ring. A token that is
    all decimal digits is ambiguous by construction -- `0000000000000010` is
    10 decimal and 16 -- so a padded token that contains a hex-only letter is
    read as hex, and an all-digit token of 16 characters or more is read as the
    padded hex it is. Decimals in these logs are byte counts and nanosecond
    totals that stay well under 16 digits, and a 16-digit decimal field would
    be a value whose width the log never declares.
    """
    sign = -1 if text.startswith("-") else 1
    text = text.lstrip("-")
    if not text:
        return None
    if text.isdigit():
        # 16+ digit all-decimal tokens are the graph grammar's padded hex.
        if len(text) >= 16:
            return sign * int(text, 16)
        return sign * int(text, 10)
    if all(c in "0123456789abcdefABCDEF" for c in text):
        return sign * int(text, 16)
    return None


def read(path):
    """Every parsed line of a serial log, in order, as (role, kind, fields)."""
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
    for _role, kind, fields in read(path):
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
    for _role, kind, fields in read(path):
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
    for _role, kind, fields in read(path):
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


def rounds(path):
    """One record per graph Round, in the order the log wrote them.

    The graph path's stages stamp each Round twice on its own clock: `prepared`
    carries `t` when the Round's Program was compiled and its copies posted,
    `fenced` carries `t` when the device's fence for that Round was observed.
    The difference is the Round's wall time on the device, which is the one
    measurement the `ROLE_FLASH_*` grammar never had for a graph run: it is a
    whole-Round interval rather than an owner-handshake point, so it prices the
    Round directly instead of summing waits and calling the total a cost.

    `prepared` also carries the Round's shape -- `template`, `rows`,
    `kernels`, `words`, `copies`, `split`, `works` -- which is what a policy
    changes and what a table must key on. `token` carries the Round's own
    outcome (`accepted`, `moved`, `nonfinite`), so a table can separate a
    Round that moved the sequence from one that emitted nothing.

    A log with no graph Rounds yields nothing, rather than a zero that would
    read as a measured instant.
    """
    pending = None
    for role, kind, fields in read(path):
        # The role word changed on 11-18 (`5a9b9673`) from the model to the
        # format: `ROLE_FLASH_ROUND` up to r155, `ROLE_GRAPH_ROUND` from r156.
        # Both are this reader's Rounds; a run before either has none.
        if role not in ("GRAPH", "FLASH") or kind != "ROUND":
            continue
        serial = fields.get("serial")
        stamp = fields.get("t")
        if isinstance(stamp, int) and isinstance(serial, int) and "template" in fields:
            # A Round's `prepared` closes any Round that never fenced, which is
            # a gap the table reports rather than dropping: the log wrote a
            # preparation whose fence never arrived.
            if pending is not None:
                yield _close(pending)
            pending = dict(serial=serial, prepared_ns=stamp,
                           token=fields.get("token"), rows=fields.get("rows"),
                           template=fields.get("template"),
                           kernels=fields.get("kernels"), words=fields.get("words"),
                           copies=fields.get("copies"), split=fields.get("split"),
                           head=fields.get("head"), works=fields.get("works"),
                           accepted=None, moved=None, nonfinite=None)
        elif pending is not None:
            # Every following ROUND line of this serial belongs to it: `fenced`
            # stamps the device's observation, `token` reports the outcome.
            pending.setdefault("_stamps", []).append((fields.get("record"), stamp, fields))
    if pending is not None:
        yield _close(pending)


def _close(record):
    """A Round's record, with the first fence or token line after its
    preparation as its own, and the interval between the two stamps."""
    stamps = record.pop("_stamps", [])
    # A Round's own lines carry no record word on the `token` line (its first
    # field IS `token=`, so nothing precedes it). So the fence is the line the
    # word names, and the outcome is the line that reports one.
    fenced = next((stamp for word, stamp, _ in stamps if word == "fenced"), None)
    token = next((fields for _, _, fields in stamps
                  if "accepted" in fields or "nonfinite" in fields), {})
    if record.get("token") is None and token.get("token") is not None:
        record["token"] = token.get("token")
    for field in ("accepted", "moved", "nonfinite"):
        if token.get(field) is not None:
            record[field] = token[field]
    record["fenced_ns"] = fenced
    record["elapsed_ns"] = fenced - record["prepared_ns"] if fenced is not None else None
    return record
