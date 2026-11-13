"""Host-only immutable pack identity checks; original GPU bytes stay opaque."""
import hashlib
from pathlib import Path
import tempfile
import unittest

from serve.image.native_programs import pack, module_sha256


class NativeProgramIdentity(unittest.TestCase):
    def test_sha_identifies_exact_packed_bytes_and_shared_original_module(self):
        source = Path('/workspaces/kernels/20261103T040556Z-compose-batch/module-203-45.cubin')
        self.assertTrue(source.is_file(), 'original production resource required')
        data = source.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        self.assertEqual(digest, 'e51b6b5828220e7a7bf8bda6211b92d9e985f909a4dab17076127bad71a4c65b')
        rows = [dict(role=role, entry='_small_copy_kernel', path=str(source), sha256=digest)
                for role in ('copy_a', 'copy_b')]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            result = pack(rows, root/'pack')
            payload = (root/'pack/programs.bin').read_bytes()
            self.assertEqual(payload, data)
            for row in result['programs']:
                self.assertEqual((row['offset'], row['bytes'], row['sha256']), (0, len(data), digest))
            rows[1]['sha256'] = '0'*64
            with self.assertRaisesRegex(ValueError, 'Changed native module SHA256'):
                pack(rows, root/'mismatch')
            self.assertFalse((root/'mismatch/programs.bin').exists())
            self.assertFalse((root/'mismatch/programs.json').exists())
        self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), digest)

    def test_legacy_absence_is_explicit_and_malformed_identity_rejected(self):
        self.assertIsNone(module_sha256({}))
        for digest in ('x'*64, 'a'*63, 'A'*64, 5, ['a']*64):
            with self.subTest(digest=digest), self.assertRaisesRegex(ValueError, 'SHA256'):
                module_sha256(dict(sha256=digest))


if __name__ == '__main__':
    unittest.main()
