"""CPU hooks observe borrowed original outputs without changing computation."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch
from models.qwen3_5.stage_capture import Capture


class Layer(torch.nn.Module):
    def forward(self, hidden_states, *, forward_batch):
        forward_batch.residual_stream = SimpleNamespace(residual=hidden_states, pending=None)
        return hidden_states+1


class Stack(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(8,4)
        self.layers = torch.nn.ModuleList([Layer(),Layer()])
    def forward(self, input_ids, positions, forward_batch, input_embeds=None):
        hidden = self.embed_tokens(input_ids) if input_embeds is None else input_embeds
        for layer in self.layers: hidden = layer(hidden, forward_batch=forward_batch)
        return hidden


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.model = Stack()


class OriginalStageCapture(unittest.TestCase):
    def test_original_multimodal_entry_observes_batch_ids_and_actual_token_rows(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); (root/'phase').write_text('reference')
            model=Model(); ids=torch.tensor([0,1,2]); positions=torch.arange(3)
            embeds=model.model.embed_tokens(ids)
            expected=model.model(None,positions,SimpleNamespace(),input_embeds=embeds)
            observer=Capture(model,root/'stages',phases=['reference'],rows=4,tail_rows=2)
            actual=model.model(input_ids=None,positions=positions,
                forward_batch=SimpleNamespace(input_ids=ids),input_embeds=embeds)
            self.assertTrue(torch.equal(actual,expected))
            self.assertTrue(observer.report['complete'])
            capture=observer.report['captures'][0]
            self.assertEqual(capture['input_ids'],[0,1,2]); self.assertEqual(capture['rows'],3)
            output=next(x for x in capture['tensors'] if x['name']=='model.output')
            self.assertEqual(output['token_start'],1); self.assertEqual(output['saved_shape'],[2,4])
            self.assertTrue(any(x['name']=='model.input_embeds' for x in capture['tensors']))

    def test_existing_loader_producer_installs_hooks_and_restores_profiler(self):
        import sys
        from kernels.capture.recording.tensors import install
        class Loader:
            def __init__(self): self.model=Model()
            def load_model(self): return marker
        marker=object(); previous=sys.getprofile()
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); (root/'phase').write_text('reference')
            loader=Loader()
            install(root, dict(method=__name__+'.Loader.load_model', attribute='model',
                producer='models.qwen3_5.stage_capture.install', directory='stages',
                arguments=dict(phases=['reference'], rows=4)))
            try:
                self.assertIs(loader.load_model(),marker)
                self.assertIs(sys.getprofile(),previous)
                loader.model.model(torch.tensor([0,1,2,3]), torch.arange(4), SimpleNamespace())
                self.assertTrue(json.loads((root/'stages/stages.json').read_text())['complete'])
            finally: sys.setprofile(previous)

    def test_selected_eager_prefills_keep_tail_rows_inputs_and_original_result(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); phase=root/'phase'; phase.write_text('startup')
            model=Model(); ids=torch.tensor([0,1,2,3]); positions=torch.arange(4)
            expected=model.model(ids,positions,SimpleNamespace())
            observer=Capture(model,root/'stages',phases=['reference','production'],rows=4,tail_rows=2)
            model.model(ids,positions,SimpleNamespace())
            self.assertEqual(observer.report['captures'], [])
            for label in ('reference','production'):
                phase.write_text(label)
                # Different-row work is neither captured nor blocked.
                model.model(ids[:1],positions[:1],SimpleNamespace())
                actual=model.model(input_ids=ids,positions=positions,forward_batch=SimpleNamespace())
                self.assertTrue(torch.equal(actual,expected))
            receipt=json.loads((root/'stages/stages.json').read_text())
            self.assertTrue(receipt['complete'])
            self.assertEqual(len(receipt['captures']),2)
            for capture in receipt['captures']:
                self.assertEqual(capture['input_ids'],[0,1,2,3])
                self.assertEqual(capture['positions'],[0,1,2,3])
                output=next(x for x in capture['tensors'] if x['name']=='model.output')
                self.assertEqual(output['shape'],[4,4]); self.assertEqual(output['saved_shape'],[2,4])
                self.assertEqual(output['token_start'],2)
                self.assertEqual((root/'stages'/output['file']).read_bytes(),expected[-2:].detach().numpy().tobytes())
                self.assertTrue(any(x['name']=='model.layers.0.residual' for x in capture['tensors']))
            self.assertFalse(model.model._forward_hooks)
            self.assertFalse(model.model.layers[0]._forward_pre_hooks)
            self.assertFalse(torch.cuda.is_initialized())

    def test_observation_write_error_is_explicit_and_does_not_break_original_model(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); (root/'phase').write_text('reference')
            model=Model(); ids=torch.tensor([0,1,2,3]); positions=torch.arange(4)
            expected=model.model(ids,positions,SimpleNamespace())
            observer=Capture(model,root/'stages',phases=['reference'],rows=4)
            observer.write=lambda *args: (_ for _ in ()).throw(OSError('observation refused'))
            result=model.model(ids,positions,SimpleNamespace())
            self.assertTrue(torch.equal(result,expected))
            receipt=json.loads((root/'stages/stages.json').read_text())
            self.assertFalse(receipt['complete']); self.assertIn('observation refused',receipt['error'])


if __name__=='__main__': unittest.main()
