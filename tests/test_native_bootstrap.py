"""Inference bootstrap metadata belongs to an admitted model input, not the kernel."""
from pathlib import Path
import tempfile
import unittest

from serve.image.native_descriptor import publication
from serve.image.native_headers import binding
from tests.test_native_stream_image import inputs


class NativeBootstrap(unittest.TestCase):
    def test_distinct_runtime_directories_have_identical_model_free_bootstrap(self):
        manifest, old = inputs()
        first, _, _ = publication(manifest, old)
        manifest['catalog'] = dict(key=9, name='another-independent-Image')
        second, _, _ = publication(manifest, old)
        self.assertNotEqual(first, second)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)/'native-image-data.h'
            # No model manifest is needed by a directory-mode kernel.
            self.assertEqual(binding({}, first[:216], output), 'runtime-directory')
            a = output.read_bytes()
            self.assertEqual(binding({}, second[:216], output), 'runtime-directory')
            self.assertEqual(a, output.read_bytes())
            self.assertEqual(a, b'/* Model metadata is read from the selected v3 disk. */\n#define MOS_NATIVE_RUNTIME_ONLY 1\n')
            with self.assertRaisesRegex(ValueError, 'training'):
                binding({}, first[:216], output, training=True)
            self.assertEqual(a, output.read_bytes())

    def test_v2_compatibility_is_explicit_and_carries_its_own_expected_header(self):
        manifest, old = inputs()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)/'native-image-data.h'
            self.assertEqual(binding(manifest, old, output), 'legacy-v2')
            content = output.read_text()
            self.assertIn('native_expected_header[216]', content)
            self.assertIn('MOS_NATIVE_MODEL_NAME "CPU-Qwen"', content)
            self.assertNotIn('MOS_NATIVE_RUNTIME_ONLY', content)
            self.assertNotIn('MOS_CAPTURED_KV_SLOTS', content)
            binding(manifest, old, output, captured=True)
            self.assertIn('MOS_CAPTURED_KV_SLOTS', output.read_text())


if __name__ == '__main__':
    unittest.main()
