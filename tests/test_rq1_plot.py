"""Plots use committed receipts and retain zeroes, gaps and provenance."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from eval.bench import rq1_plot


def receipt(case, job, value=.8, **extra):
    return dict(part='RQ1', point=case, scene=case, date='2026-12-04', commit='measured-commit',
        job='/jobs/bench-'+job, source='/jobs/bench-'+job+'/window.json',
        report='results/bench/report.json', metric='slo_attainment', statistic='value',
        value=value, n=10, baseline='fixed-modelos' in case, **extra)


class Rq1Plot(unittest.TestCase):
    def point(self, document, sweep="count", system="modelos", x=2):
        return next(p for p in document["sweeps"][sweep][system] if p["x"] == x)

    def test_recovered_reports_keep_original_job_order_and_failed_zero(self):
        new = receipt('rq1-count-2-modelos', '2000000000000000000', 0, exitcode=1)
        old = receipt('rq1-count-2-modelos', '1000000000000000000', 1)
        old['date'] = '2030'
        missing = dict(receipt('rq1-count-2-fixed-modelos', '3000000000000000000'), metric='tpot_ms')
        document = rq1_plot.collect([new, old, missing])
        self.assertEqual(self.point(document)['measurement'], new)
        self.assertEqual(document['receipts'], [new, old, missing])
        self.assertIsNone(self.point(document, system='fixed-modelos')['measurement'])

    def test_rate_and_scale_reference_the_original_count_eight_receipt(self):
        row = receipt('rq1-count-8-fixed-modelos', '1000000000000000000')
        document = rq1_plot.collect([row])
        for sweep, x in (("count", 8), ("rate", .5), ("slo", 1)):
            self.assertEqual(self.point(document, sweep, 'fixed-modelos', x)['measurement'], row)

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "Matplotlib environment required")
    def test_export_has_vector_figures_and_nulls_for_missing_measurements(self):
        for rows in ([], [receipt('rq1-count-2-modelos', '1000000000000000000', 0)]):
            document = rq1_plot.collect(rows)
            with tempfile.TemporaryDirectory() as temporary:
                output = Path(temporary)
                rq1_plot.render(document, output)
                self.assertEqual(json.loads((output/'rq1-budget.json').read_text()), document)
                self.assertIn('<svg', (output/'rq1-budget.svg').read_text())
                self.assertTrue((output/'rq1-budget.pdf').read_bytes().startswith(b'%PDF'))
                self.assertGreater((output/'rq1-budget.png').stat().st_size, 0)
