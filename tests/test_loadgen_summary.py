"""Missing responses remain failed offers and serialize through the real envelope."""
import json
import tempfile
import unittest
from pathlib import Path
from eval.loadgen.client import Case, Request, summarize
from eval.result import save

class SummaryTest(unittest.TestCase):
    def test_no_first_token_keeps_failed_offers_in_rank_and_slo(self):
        case = Case(dict(case_id="one", text="hello", shape="1/2"),
                    reference_engine="sglang", final_text_gate=False, url="http://local", model="m")
        case.model_id = "m"
        good = Request(case, 0)
        good.due = good.dispatched = good.enqueued = 1_000_000
        good.first, good.last, good.done = 11_000_000, 21_000_000, 22_000_000
        good.complete, good.output_count = True, 2
        missing = Request(case, 0)
        missing.due = missing.dispatched = missing.enqueued = 1_000_000
        missing.done = 120_001_000_000
        missing.error = "timeout"
        result = summarize([good, missing], 120, None, 1,
                           final_text_gate=False, replay=True)
        self.assertEqual(result["ttft_p50_ms"], 10)
        self.assertIsNone(result["ttft_p99_ms"])
        self.assertEqual(result["requests_without_first_token"], 1)
        self.assertEqual(result["failed_or_short"], 1)
        self.assertEqual(result["interactive_slo"]["fraction_slo_without_exact"], .5)
        self.assertEqual(result["models"][0]["fraction_slo"], .5)
        with tempfile.TemporaryDirectory() as t:
            path = Path(t) / "perf-done.json"
            save(path, dict(pass_=False, measurements=result))
            loaded = json.loads(path.read_text(), parse_constant=lambda x: self.fail(x))
        self.assertFalse(loaded["pass_"])
        self.assertEqual(loaded["measurements"]["requests"], 2)
        all_missing = summarize([missing], 120, None, 1, final_text_gate=False, replay=True)
        self.assertIsNone(all_missing["ttft_p50_ms"])
        self.assertEqual(all_missing["complete"], 0)
        json.dumps(all_missing, allow_nan=False)
