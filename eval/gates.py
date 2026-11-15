"""Own-worker token/text gates and the plan section 2 mismatch policy."""

import json
from pathlib import Path


class ExactGate:
    """The exact-ID and final-text predicate, compared here rather than in C.

    A caller may still hand a library path; the comparison is the same either
    way, so the answer does not depend on whether a shared object could be
    loaded.
    """

    def __init__(self, library=None):
        self.library = Path(library) if library else None

    def matches(self, expected, text, actual, actual_text, ids_required=True):
        expected, actual = list(expected or []), list(actual or [])
        same_text = (text or "") == (actual_text or "")
        if not ids_required:
            return same_text
        return same_text and expected == actual


class Oracle(ExactGate):
    def __init__(self, path, library=None):
        super().__init__(library)
        self.path = Path(path)
        source = json.loads(self.path.read_text())
        self.cases = source["cases"] if isinstance(source, dict) else source
        self.provenance = source.get("provenance") if isinstance(source, dict) else None

    def check(self, expected, text, actual, actual_text, check_text=True):
        expected, actual = expected or [], actual or []
        count = max(len(expected), len(actual))
        mismatches = abs(len(expected)-len(actual)) + sum(a != b for a,b in zip(expected,actual))
        return dict(exact_tokens=expected == actual,
            exact_text=(text == actual_text) if check_text else None,
            token_mismatches=mismatches, compared_tokens=count,
            token_mismatch_rate=mismatches/count if count else None,
            text_mismatch=(text != actual_text) if check_text else None)


def policy(summary, engine, *, open_loop=False, batch=1, saturation_expected=False):
    """All engines count completed expected-length requests; mismatch is reported.

    `saturation_expected` is a rate-sweep trace past the system's capacity: the
    fraction inside the SLO is the measurement, so an incomplete request is the
    observation rather than a failure of the trace.
    """
    offered = summary["requests"]
    complete = summary["complete"]
    mismatches = summary.get("mismatched_complete_streams", 0)
    unavailable = summary.get("exact_gate_unavailable", 0)
    comparable = complete - unavailable
    return {
        "policy": "report-mismatch-completion-count",
        "gate": "expected_output_token_count",
        "mismatch_rate_complete": mismatches / comparable if comparable else None,
        "mismatch_rate_offered": mismatches / offered if offered and not unavailable else None,
        "comparison_complete_count": comparable,
        "comparison_unavailable_count": unavailable,
        "failed_or_short": offered - complete,
        "pass_": bool(offered and (complete == offered or saturation_expected)),
        "goodput_with_exact": summary.get("interactive_slo", {}).get("goodput_rps_with_exact"),
        "goodput_without_exact": summary.get("interactive_slo", {}).get("goodput_rps_without_exact"),
    }


def require_owner_trace(summary):
    """Only incomplete expected-length requests fail; other fields are observations."""
    count = summary.get("requests", 0)
    if not count or summary.get("complete") != count:
        raise AssertionError("Owner requests did not complete with expected output counts")
    return policy(summary, "modelos", open_loop=True)
