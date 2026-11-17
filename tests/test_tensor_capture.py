"""Original tensor storage export on CPU; no CUDA context or model execution."""
import json
from pathlib import Path
import tempfile
import unittest

import torch
from kernels.capture.recording.tensors import capture, install


class TensorCapture(unittest.TestCase):
    def test_transposed_sliced_and_aliased_storage_keeps_bytes_and_views(self):
        model = torch.nn.Module()
        model.text = torch.nn.Module()
        raw = torch.arange(24, dtype=torch.float32).reshape(4, 6)
        model.text.register_buffer('base', raw)
        model.text.register_buffer('transposed', raw.t())
        model.text.register_buffer('slice', raw[1:3, 1:5])
        model.text.derived_scale = raw[0, :1]
        model.vision = torch.nn.Linear(2, 2)
        with tempfile.TemporaryDirectory() as temporary:
            report = capture(model, temporary, ['text.'], chunk_bytes=12)
            rows = {row['name']:row for row in report['tensors']}
            self.assertEqual(set(rows), {'text.base', 'text.transposed', 'text.slice', 'text.derived_scale'})
            self.assertEqual(len(report['extents']), 1)
            self.assertEqual(rows['text.base']['offset'], rows['text.transposed']['offset'])
            self.assertEqual(rows['text.transposed']['stride'], [1, 6])
            self.assertEqual(rows['text.slice']['stride'], [6, 1])
            data = (Path(temporary)/report['payload']['file']).read_bytes()
            self.assertEqual(data, raw.numpy().tobytes())
            at=rows['text.slice']['offset']
            self.assertEqual(data[at:at+4],raw[1,1].numpy().tobytes())
            self.assertTrue(json.loads(next(Path(temporary).glob('*.json')).read_text())['complete'])
        self.assertFalse(torch.cuda.is_initialized())

    def test_disjoint_tensors_are_aligned_without_exporting_intervening_storage(self):
        model = torch.nn.Module()
        model.register_buffer('first', torch.tensor([1, 2, 3], dtype=torch.int32))
        model.register_buffer('second', torch.tensor([7, 8], dtype=torch.bfloat16))
        with tempfile.TemporaryDirectory() as temporary:
            report = capture(model, temporary, ['first', 'second'], chunk_bytes=3)
            self.assertEqual(len(report['extents']), 2)
            rows={r['name']:r for r in report['tensors']}
            data=(Path(temporary)/report['payload']['file']).read_bytes()
            for name,tensor in [('first',model.first),('second',model.second)]:
                row=rows[name]
                self.assertEqual(row['offset']%4096,0)
                self.assertEqual(data[row['offset']:row['offset']+row['bytes']],tensor.view(torch.uint8).numpy().tobytes())

    def test_loader_return_keeps_original_result_and_restores_the_profiler(self):
        import sys
        class Loader:
            def __init__(self):
                self.model = torch.nn.Linear(2, 2)
            def load_model(self):
                return marker
        marker = object()
        previous = sys.getprofile()
        with tempfile.TemporaryDirectory() as temporary:
            install(temporary, dict(method=__name__+'.Loader.load_model', attribute='model', prefixes=['weight', 'bias']))
            try:
                self.assertIs(Loader().load_model(), marker)
                self.assertIs(sys.getprofile(), previous)
                self.assertEqual(len(list((Path(temporary)/'tensors').glob('*.json'))), 1)
            finally:
                sys.setprofile(previous)

    def test_empty_selection_is_explicit(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, 'No original tensors'):
                capture(torch.nn.Linear(2, 2), temporary, ['absent.'])


if __name__ == '__main__':
    unittest.main()
