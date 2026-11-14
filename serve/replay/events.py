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

from serve.eval.counters import FIELDS

# The prompt path publishes its costs under two kinds, one per chunk phase, and
# the design's cost table needs them as one record. A kind here is the text
# after `ROLE_FLASH_`, which is what parse_line returns.
_PROMPT = "PROMPT"
_PREFILL_TIME = "PREFILL_TIME"
_PREFILL_STAGES = "PREFILL_STAGES"
_DECODE = "DECODE"
_FIRST = "FIRST"
_KERNEL = "KERNEL"

# A value is one integer or a space-separated list of them (`tokens=248045 846 198`).
# Symbolic values (`policy=strata`) are kept as text, because a cost table keys on
# a numeric field and a reader asking for one must not see a guessed number.
_LINE = re.compile(r"^ROLE_FLASH_([A-Z_]+) (.*)$")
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
                       "first": {}, "decode": [], "kernels": []}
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
        elif kind == _DECODE:
            if current is not None:
                current["decode"].append(fields)
        elif kind == _KERNEL:
            if current is not None:
                current["kernels"].append(fields)
    return order


def programs(path):
    """Program cost as the model reports it: {program: (launches, ns)}.

    `ROLE_FLASH_KERNEL` is a running total per reporting window and may repeat
    a Program across windows, so the last report wins rather than summing twice.
    """
    totals = {}
    for kind, fields in read(path):
        if kind == _KERNEL and "program" in fields:
            totals[fields["program"]] = (fields.get("launches", 0), fields.get("ns", 0))
    return totals


def covered(name):
    """Whether a profile word is one this log's lines carry, so a cost table can
    say which parts of a Step it predicts and which it does not."""
    return name in FIELDS