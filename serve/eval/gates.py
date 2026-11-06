"""Own-worker token/text gates and the plan section 2 mismatch policy."""

import ctypes
import json
import os
from pathlib import Path


class ExactGate:
    def __init__(self, library=None):
        library = library or os.environ.get("MODELOS_GATE_LIBRARY")
        if not library:
            raise RuntimeError(
                "Missing MODELOS_GATE_LIBRARY; use ./modelos test or ./modelos build"
            )
        self.library = ctypes.CDLL(str(library))
        self.exact = self.library.modelos_gate_exact
        pointer = ctypes.POINTER(ctypes.c_int32)
        self.exact.argtypes = [
            pointer,
            ctypes.c_size_t,
            ctypes.c_char_p,
            ctypes.c_size_t,
            pointer,
            ctypes.c_size_t,
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.c_int,
        ]
        self.exact.restype = ctypes.c_int

    def matches(self, expected, text, actual, actual_text, ids_required=True):
        expected, actual = expected or [], actual or []
        left = (ctypes.c_int32 * len(expected))(*expected)
        right = (ctypes.c_int32 * len(actual))(*actual)
        a, b = text.encode(), actual_text.encode()
        return bool(
            self.exact(left, len(left), a, len(a), right, len(right), b, len(b), ids_required)
        )


class Oracle(ExactGate):
    def __init__(self, path, library):
        super().__init__(library)
        self.path = Path(path)
        source = json.loads(self.path.read_text())
        self.cases = source["cases"] if isinstance(source, dict) else source
        self.provenance = source.get("provenance") if isinstance(source, dict) else None
        if not self.cases:
            raise ValueError("Empty original-worker oracle")

    def check(self, expected, text, actual, actual_text, check_text=True):
        if not self.matches(
            expected, text if check_text else "", actual, actual_text if check_text else ""
        ):
            raise AssertionError(("exact token/text gate", actual, expected, actual_text, text))


def policy(summary, engine, *, open_loop=False, batch=1):
    """Mismatch is reported for every engine; failed/short rows never earn goodput.

    Open-loop composition-dependent BF16 and vLLM closed B>=4 are reportable
    with both exact and non-exact rates. All other closed gates require exact.
    This does not qualify a trace's clocks, corpus, feature parity or quiet host.
    """
    offered = summary["requests"]
    complete = summary["complete"]
    mismatches = summary["mismatched_complete_streams"]
    unavailable = summary.get("exact_gate_unavailable", 0)
    composition_rule = open_loop or (engine == "vllm" and batch >= 4)
    return {
        "policy": "report-composition-mismatch" if composition_rule else "exact",
        "gate": "final_text" if engine == "trtllm" else "token_ids_and_text",
        "mismatch_rate_complete": mismatches / complete if complete else None,
        "mismatch_rate_offered": mismatches / offered if offered else None,
        "failed_or_short": offered - complete,
        "pass_": bool(
            complete
            and not unavailable
            and (composition_rule or not mismatches)
            and summary.get("protocol_completed", True)
            and summary.get("per_token_sse_qualified", True)
        ),
        "goodput_with_exact": summary.get("interactive_slo", {}).get("goodput_rps_with_exact"),
        "goodput_without_exact": summary.get("interactive_slo", {}).get(
            "goodput_rps_without_exact"
        ),
    }


def require_owner_trace(summary):
    """Functional owner-capability traces require complete exact responses."""
    count = summary.get("requests", 0)
    valid = (
        count > 0
        and summary.get("complete") == count
        and summary.get("exact_streams") == count
        and summary.get("failed_or_short") == 0
        and summary.get("mismatched_complete_streams") == 0
        and summary.get("exact_gate_unavailable") == 0
        and summary.get("dispatch_qualified") is True
        and summary.get("per_token_sse_qualified") is True
    )
    if not valid:
        raise AssertionError("Owner capability open trace failed; see retained open.json")
    return policy(summary, "modelos", open_loop=True)
