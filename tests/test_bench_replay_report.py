"""A failed replay still reports the actual saved per-model measurements."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from eval.bench.bench import report_witness

class ReplayReportTest(unittest.TestCase):
    def test_outer_failure_keeps_partial_and_zero_completion_rows(self):
        measured = dict(requests=3, complete=1, mismatch_rate_complete=None, models=[
            dict(model_id="native", requests=1, complete=1, slo_requests=1, fraction_slo=1),
            dict(model_id="flash", requests=2, complete=0, slo_requests=0, fraction_slo=0)])
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            (path / "perf-done.json").write_text(json.dumps(dict(pass_=False, measurements=measured)))
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                report_witness(dict(pass_=False, error="adapter failed"), path)
        text = output.getvalue()
        self.assertIn("FAIL  1/3 requests completed", text)
        self.assertIn("native: completed 1/1; SLO 1/1 (100.00%)", text)
        self.assertIn("flash: completed 0/2; SLO 0/2 (0.00%)", text)
        self.assertIn("mismatch rate: unavailable", text)
        self.assertNotIn("no segment", text)

    def test_all_failed_replay_reports_zero_and_retains_failure(self):
        with tempfile.TemporaryDirectory() as d:
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                report_witness(dict(pass_=False, measurements=dict(requests=2, complete=0)), Path(d))
        self.assertIn("FAIL  0/2 requests completed", output.getvalue())
        self.assertNotIn("no segment", output.getvalue())

    def test_witness_without_a_finished_segment_keeps_its_existing_report(self):
        with tempfile.TemporaryDirectory() as d:
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                report_witness(dict(pass_=False), Path(d))
        self.assertIn("no segment finished", output.getvalue())
