import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from kernels.capture.image import esp


class MkfsVfatLookupTest(unittest.TestCase):
    def test_falls_back_to_sbin_and_reports_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            tool = Path(tmp) / 'mkfs.vfat'
            tool.touch(mode=0o755)
            with patch.dict(os.environ, {'PATH': '/nonexistent'}):
                with patch.object(esp, 'SBIN', tmp):
                    self.assertEqual(esp.mkfs_vfat(), str(tool))
                with patch.object(esp, 'SBIN', '/nonexistent'):
                    with self.assertRaisesRegex(RuntimeError, 'dosfstools'):
                        esp.mkfs_vfat()


if __name__ == '__main__':
    unittest.main()
