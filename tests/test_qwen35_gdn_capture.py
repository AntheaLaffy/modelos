"""CPU-only original wrapper calls and selected-slot graph snapshot lifetime."""
import json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
import torch
from models.qwen3_5.stage_capture import Capture

class GdnSnapshot(unittest.TestCase):
    def fixture(self,root):
        model=torch.nn.Module();model.model=torch.nn.Module();layer=torch.nn.Identity();layer.layer_id=0
        model.model.layers=torch.nn.ModuleList([torch.nn.Module()]);model.model.layers[0].linear_attn=torch.nn.Module();model.model.layers[0].linear_attn.attn=layer
        conv=torch.arange(40,dtype=torch.bfloat16).reshape(5,4,2)
        ssm=torch.arange(40,dtype=torch.float32).reshape(5,2,2,2)
        indices=torch.tensor([1,3],dtype=torch.int32);calls=[]
        backend_module=NS();kernel_module=NS()
        def convolution(value):calls.append('conv');conv.add_(1);return (value,value+1,value+2,value+3)
        def recurrence(*,out):calls.append('recurrence');ssm.add_(10);out.fill_(9)
        class Backend:
            def forward_decode(self,layer,forward_batch,mixed_qkv,a,b):
                calls.append(('decode',layer,forward_batch,a,b));result=backend_module.fused_qkvzba_causal_conv1d_update_contiguous(mixed_qkv)
                out=torch.zeros_like(mixed_qkv);kernel_module.fused_recurrent_gated_delta_rule_packed_decode(out=out);return out
        backend_module.GDNAttnBackend=Backend;backend_module.fused_qkvzba_causal_conv1d_update_contiguous=convolution
        kernel_module.fused_recurrent_gated_delta_rule_packed_decode=recurrence
        original=Backend.forward_decode
        with patch('importlib.import_module',side_effect=[backend_module,kernel_module]):
            observer=Capture(model,root/'stages',phases=['reference'],decode_positions=[130],decode_rows=2,gdn_state=True)
        backend=Backend();backend.req_to_token_pool=NS(mamba2_layer_cache=lambda key:NS(conv=[conv],temporal=ssm));backend.forward_metadata=NS(mamba_cache_indices=indices)
        return NS(observer=observer,backend=backend,layer=layer,conv=conv,ssm=ssm,indices=indices,calls=calls,original=original,backend_module=backend_module,kernel_module=kernel_module,convolution=convolution,recurrence=recurrence)

    def test_state_slot_is_selected_from_copied_actual_indices_not_batch_order(self):
        with tempfile.TemporaryDirectory()as directory:
            root=Path(directory);f=self.fixture(root);o=f.observer;graph=object()
            try:
                o.graph_active=dict(ids=torch.tensor([5,6]),positions=torch.full((3,2),130),views=[])
                o.graph_templates[id(graph)]=o.graph_active;o.graph_storage.append(o.graph_active)
                actual=f.backend.forward_decode(layer=f.layer,forward_batch='batch',mixed_qkv=torch.ones((2,4)),a='a',b='b')
                self.assertTrue(torch.equal(actual,torch.full((2,4),9.)))
                self.assertEqual(f.calls,[('decode',f.layer,'batch','a','b'),'conv','recurrence'])
                # Subsequent graph-writer mutations cannot change snapshots.
                f.indices.fill_(0);f.conv.fill_(99);f.ssm.fill_(99)
                o.graph_active=None;(root/'phase').write_text('reference');o.graph_replayed(graph)
                self.assertTrue(o.report['complete']);c=o.report['captures'][0]
                rows={v['name']:v for v in c['tensors']};before=rows['gdn.ssm.before'];after=rows['gdn.ssm.after']
                self.assertEqual((before['state_slot'],before['batch_row'],before['state_indices']),(3,1,[1,3]))
                self.assertEqual(before['saved_shape'],[1,2,2,2]);self.assertEqual(before['row_kind'],'state')
                a=torch.frombuffer(bytearray((o.root/before['file']).read_bytes()),dtype=torch.float32)
                b=torch.frombuffer(bytearray((o.root/after['file']).read_bytes()),dtype=torch.float32)
                self.assertTrue(torch.equal(a,torch.arange(24,32,dtype=torch.float32)));self.assertTrue(torch.equal(b,a+10))
                self.assertEqual(set(rows),{'gdn.conv.before','gdn.ssm.before','gdn.conv.after','gdn.ssm.after','gdn.convolution.qkv','gdn.convolution.z','gdn.convolution.b','gdn.convolution.a','gdn.recurrent.output'})
                self.assertIs(f.backend_module.GDNAttnBackend.forward_decode,f.original)
                self.assertIs(f.backend_module.fused_qkvzba_causal_conv1d_update_contiguous,f.convolution)
            finally:o.close_gdn()

    def test_other_layer_keeps_original_calls_without_snapshotting_its_state(self):
        with tempfile.TemporaryDirectory()as directory:
            f=self.fixture(Path(directory));o=f.observer
            try:
                o.graph_active=dict(views=[])
                result=f.backend.forward_decode(layer=NS(layer_id=3),forward_batch='batch',mixed_qkv=torch.ones((2,4)),a='a',b='b')
                self.assertTrue(torch.equal(result,torch.full((2,4),9.)))
                self.assertEqual(o.graph_active['views'],[])
                self.assertEqual(len(f.calls),3);self.assertFalse(o.gdn_active)
            finally:o.close_gdn()

    def test_missing_state_observation_does_not_skip_original_decode(self):
        with tempfile.TemporaryDirectory()as directory:
            f=self.fixture(Path(directory));o=f.observer
            try:
                o.graph_active=dict(views=[]);f.backend.req_to_token_pool=NS(mamba2_layer_cache=lambda key:None)
                result=f.backend.forward_decode(layer=f.layer,forward_batch='batch',mixed_qkv=torch.ones((2,4)),a='a',b='b')
                self.assertTrue(torch.equal(result,torch.full((2,4),9.)));self.assertIn('error',o.report)
                self.assertEqual(len(f.calls),3)
            finally:o.close_gdn()
if __name__=='__main__':unittest.main()
