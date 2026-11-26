"""The plotted controls retain source receipts, failed offers and missing points."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from eval.bench import rq1_plot


def receipt(case, date, job, attainment=.8, complete=8, **extra):
    return dict(case=case, date=date, raw_data=[f"/original/jobs/{job}/done.json"],
                pass_=False, values=dict(measurements=dict(measurements=dict(
                    requests=10, complete=complete,
                    scaled_slo=dict(attainment=attainment, models=2, models_at_90pct=1)))), **extra)


class Rq1Plot(unittest.TestCase):
    def point(self, document, sweep="count", system="modelos", x=2):
        return next(p for p in document["sweeps"][sweep][system] if p["x"] == x)

    def test_append_recovery_does_not_replace_newer_failed_measurements(self):
        new = receipt("rq1-count-2-modelos", "2026-11-26", "new", 0.0, 0)
        old = receipt("rq1-count-2-modelos", "2026-11-25", "old", 1.0, 10)
        document = rq1_plot.collect([new, old])
        value = self.point(document)["measurement"]
        self.assertEqual((value["attainment"], value["complete"], value["requests"]), (0, 0, 10))
        self.assertEqual(value["raw_data"], new["raw_data"])
        self.assertIsNone(self.point(document, system="fixed-modelos")["measurement"])

    def test_void_receipts_and_startup_refusal_do_not_become_zeroes(self):
        old = receipt("rq1-count-2-modelos", "2026-11-25", "old")
        void = receipt("rq1-count-2-modelos", "2026-11-26", "void", 1.0)
        refusal = dict(case="rq1-count-2-modelos", date="2026-11-27",
                       raw_data=["/original/jobs/refusal/done.json"], pass_=False,
                       values={"error": "reservation refused"})
        document = rq1_plot.collect([old, void, refusal], {"void"})
        point = self.point(document)
        self.assertEqual(point["measurement"]["raw_data"], old["raw_data"])
        self.assertTrue(point["measurement"]["newer_attempt_without_measurement"])
        self.assertEqual(point["latest_attempt"]["raw_data"], refusal["raw_data"])
        self.assertIsNone(self.point(rq1_plot.collect([refusal]))["measurement"])

    def test_rate_and_scale_reference_the_original_count_eight_receipt(self):
        row = receipt("bench-rq1-count-8-fixed-modelos", "2026-11-26", "eight")
        document = rq1_plot.collect([row])
        for sweep, x in (("count", 8), ("rate", .5), ("slo", 1)):
            point = self.point(document, sweep, "fixed-modelos", x)
            self.assertEqual(point["case"], "rq1-count-8-fixed-modelos")
            self.assertEqual(point["measurement"]["raw_data"], row["raw_data"])

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "Matplotlib environment required")
    def test_export_has_vector_figures_and_nulls_for_missing_measurements(self):
        document = rq1_plot.collect([receipt("rq1-count-2-modelos", "2026-11-26", "one")])
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            rq1_plot.render(document, output)
            exported = json.loads((output / "rq1-budget.json").read_text())
            self.assertEqual(exported, document)
            self.assertIsNone(self.point(exported, system="fixed-modelos")["measurement"])
            self.assertIn("<svg", (output / "rq1-budget.svg").read_text())
            self.assertTrue((output / "rq1-budget.pdf").read_bytes().startswith(b"%PDF"))
            self.assertGreater((output / "rq1-budget.png").stat().st_size, 0)
