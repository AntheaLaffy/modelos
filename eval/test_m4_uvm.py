import unittest

from eval import m4_uvm


class M4SummaryTest(unittest.TestCase):
    def test_median_and_effective_bandwidth_per_size(self):
        rows = [dict(mib=1024, fault_migrate_ms=m, prefetch_hint_ms=50.0, pinned_copy_ms=40.0, resident_read_ms=1.0)
                for m in (100.0, 300.0, 200.0)]
        (s,) = m4_uvm.summarize(rows)
        self.assertEqual(s["repeats"], 3)
        self.assertEqual(s["fault_migrate_ms"], 200.0)
        self.assertAlmostEqual(s["pinned_copy_gbps"], (2**30 / 1e9) / 0.040)


if __name__ == "__main__":
    unittest.main()
