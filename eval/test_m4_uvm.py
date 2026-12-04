from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from eval import m4_guest, m4_uvm


class M4SummaryTest(unittest.TestCase):
    def test_dry_run_does_not_create_or_boot_a_job(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)/'not-submitted'
            output = StringIO()
            with patch('sys.argv', ['m4_guest', '--run', str(run), '--dry-run']), \
                 patch.object(m4_guest, 'initrd') as initrd, \
                 patch.object(m4_guest, 'launch') as launch, redirect_stdout(output):
                self.assertEqual(m4_guest.main(), 0)
            self.assertFalse(run.exists())
            initrd.assert_not_called()
            launch.assert_not_called()
            self.assertIn('--sizes 256,1024,4096 --repeats 5', output.getvalue())

    def test_median_and_effective_bandwidth_per_size(self):
        rows = [dict(mib=1024, fault_migrate_ms=m, prefetch_hint_ms=50.0, pinned_copy_ms=40.0, resident_read_ms=1.0)
                for m in (100.0, 300.0, 200.0)]
        (s,) = m4_uvm.summarize(rows)
        self.assertEqual(s["repeats"], 3)
        self.assertEqual(s["fault_migrate_ms"], 200.0)
        self.assertAlmostEqual(s["pinned_copy_gbps"], (2**30 / 1e9) / 0.040)


if __name__ == "__main__":
    unittest.main()
