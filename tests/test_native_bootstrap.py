"""Inference bootstrap metadata belongs to an admitted model input, not the kernel."""
import unittest

from serve.image.native_descriptor import publication
from serve.image.native_headers import validate_directory
from tests.test_native_stream_image import inputs


class NativeBootstrap(unittest.TestCase):
    def test_distinct_runtime_directories_have_identical_model_free_bootstrap(self):
        manifest, old = inputs()
        first, _, _ = publication(manifest, old)
        manifest['catalog'] = dict(key=9, name='another-independent-Image')
        second, _, _ = publication(manifest, old)
        self.assertNotEqual(first, second)
        # Admission consumes only the directory header and writes no kernel input.
        self.assertEqual(validate_directory(first[:216]), 'runtime-directory')
        self.assertEqual(validate_directory(second[:216]), 'runtime-directory')
        with self.assertRaisesRegex(ValueError, 'training'):
            validate_directory(first[:216], training=True)

    def test_legacy_native_metadata_cannot_create_a_model_specific_kernel_header(self):
        manifest, old = inputs()
        with self.assertRaisesRegex(ValueError, 'self-describing v3'):
            validate_directory(old)


if __name__ == '__main__':
    unittest.main()
