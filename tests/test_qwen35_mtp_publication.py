# SPDX-License-Identifier: MIT
"""Inert byte fixtures: the sole-file MTP publication preserves retained data."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from models.qwen3_5 import mtp_image


class MtpPublication(unittest.TestCase):
    def fixture(self, root):
        original = b'OLDHEAD!' + bytes(range(8, 256))
        (root / 'image.bin').write_bytes(original)
        old = {'layout': {'rope_offset': 64, 'programs_offset': 80, 'programs_bytes': 32}}
        (root / 'image.json').write_text(json.dumps(old))
        (root / 'payload.bin').write_bytes(b'P' * 32)
        (root / 'original.cubin').write_bytes(original[80:112])
        (root / 'mtp.cubin').write_bytes(b'N' * 16)
        manifest = {
            'layout': {'rope_offset': 128, 'programs_offset': 144, 'programs': []},
            'hybrid_metadata': {'offset': 104},
            'runtime_descriptor': {'offset': 192},
        }
        report = {
            'image_bytes': 256,
            'payload_extents': [{'offset': 64, 'source': 0, 'bytes': 32, 'file': str(root / 'payload.bin')}],
            'modules': [
                {'offset': 0, 'bytes': 32, 'file': str(root / 'original.cubin')},
                {'offset': 32, 'bytes': 16, 'file': str(root / 'mtp.cubin')},
            ],
        }
        prepared = manifest, b'NEWHEAD!', b'D' * 32, b'M' * 16, report
        return original, old, prepared

    def test_same_inode_body_finishes_before_valid_header_and_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original, old, prepared = self.fixture(root)
            inode = (root / 'image.bin').stat().st_ino
            headers = []

            def read_header(manifest, stream):
                stream.seek(0)
                header = stream.read(8)
                headers.append(header)
                self.assertEqual(header, b'OLDHEAD!' if manifest == old else b'NEWHEAD!')

            def verify_body(stream, rows, size):
                stream.seek(0)
                raw = stream.read()
                self.assertEqual(raw[:8], bytes(8))
                self.assertEqual(raw[8:64], original[8:64])
                self.assertEqual(raw[64:96], b'P' * 32)
                self.assertEqual(raw[104:120], b'M' * 16)
                self.assertEqual(raw[128:144], original[64:80])
                self.assertEqual(raw[144:176], original[80:112])
                self.assertEqual(raw[176:192], b'N' * 16)
                self.assertEqual(raw[192:224], b'D' * 32)
                self.assertEqual((rows, size), ([], 256))

            with patch.object(mtp_image.native_descriptor, 'read_published', side_effect=read_header), \
                 patch.object(mtp_image.native_image, 'verify_program_payload', side_effect=verify_body) as verify:
                mtp_image.publish(root, prepared)
            self.assertEqual(headers, [b'OLDHEAD!', b'NEWHEAD!'])
            verify.assert_called_once()
            self.assertEqual((root / 'image.bin').stat().st_ino, inode)
            self.assertEqual(json.loads((root / 'image.json').read_text()), prepared[0])
            self.assertEqual((root / 'payload.bin').read_bytes(), b'P' * 32)
            self.assertEqual((root / 'original.cubin').read_bytes(), original[80:112])
            self.assertEqual(prepared[-1]['tail_copy']['read_after_write_mismatches'], 0)

    def test_body_failure_leaves_header_invalid_and_original_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, old, prepared = self.fixture(root)
            # Use a nonexistent inert fixture path; raw recorded inputs are never removed.
            prepared[-1]['modules'][1]['file'] = str(root / 'missing.cubin')
            with patch.object(mtp_image.native_descriptor, 'read_published'):
                with self.assertRaises(FileNotFoundError):
                    mtp_image.publish(root, prepared)
            self.assertEqual((root / 'image.bin').read_bytes()[:8], bytes(8))
            self.assertEqual(json.loads((root / 'image.json').read_text()), old)
            self.assertEqual((root / 'payload.bin').read_bytes(), b'P' * 32)


if __name__ == '__main__':
    unittest.main()
