"""Retain completed source phases when a later request fails."""
import json
from pathlib import Path
import tempfile
import unittest

from kernels.capture.offload.context_capture import capture_requests


class ContextCaptureTests(unittest.TestCase):
    def test_main_failure_keeps_completed_bootstrap_and_propagates(self):
        class Engine:
            def __init__(self):
                self.calls = []

            def generate(self, ids, count, *args):
                self.calls.append((ids, count))
                if len(self.calls) == 1:
                    return iter([None, 7])
                raise RuntimeError('source request failed')

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'bootstrap.json'
            engine = Engine()
            with self.assertRaisesRegex(RuntimeError, 'source request failed'):
                capture_requests(engine, [1, 2, 3], 64,
                                 lambda row: path.write_text(json.dumps(row)))
            self.assertEqual(json.loads(path.read_text()), dict(input_ids=[1], output_ids=[7]))
            self.assertEqual(engine.calls, [([1], 1), ([1, 2, 3], 64)])
