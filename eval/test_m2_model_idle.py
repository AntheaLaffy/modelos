import unittest
import json
from pathlib import Path
import tempfile

from eval import m2_model_idle as m2


class ModelIdleTest(unittest.TestCase):
    def test_w3_arrivals_without_completions_leave_all_idle_coordinates_missing(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            root = Path(directory)
            for name in ('azure-code', 'azure-conv', 'burst'):
                (root / (name + '.jsonl')).write_text('\n'.join(json.dumps(dict(
                    source_arrival_s=t, model_id='replay', input_tokens=10, output_tokens=10))
                    for t in (0, 10, 30)))
            receipt = m2.audit_w3(root)
            self.assertEqual(len(receipt['figure_numbers']), 21)
            self.assertFalse(receipt['gpu_started'])
            self.assertEqual(receipt['source_statistics'][0]['source_span_s'], 30)
            for row in receipt['figure_numbers']:
                self.assertIsNone(next(iter(row['metrics'].values()))['value'])
                self.assertIn('No request end time', row['missing'])

    def test_idle_fractions_over_a_short_day(self):
        rows = [
            # model a: two overlapping invocations, 0-30 s and 20-60 s
            dict(app="a", func="f", end_timestamp="30", duration="30"),
            dict(app="a", func="f", end_timestamp="60", duration="40"),
            # model b: one invocation, 120-150 s
            dict(app="b", func="g", end_timestamp="150", duration="30"),
        ]
        r = m2.analyse(rows, day_s=600)
        self.assertEqual(r["models"], 2)
        a, b = r["per_model"]
        self.assertAlmostEqual(a["idle_time_fraction"], 1 - 60 / 600)
        self.assertAlmostEqual(b["idle_time_fraction"], 1 - 30 / 600)
        self.assertAlmostEqual(a["idle_minutes_fraction"], 1 - 1 / 10)
        self.assertAlmostEqual(r["fixed_share_vram_time_idle"], (0.9 + 0.95) / 2)


if __name__ == "__main__":
    unittest.main()
