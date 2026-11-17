# SPDX-License-Identifier: MIT
import tempfile
import unittest
from pathlib import Path
import torch
from models.qwen3_5.probe import selection,tensor_view,payload
from kernels.capture.recording.tensors import install


class Method:
    def apply(self,module,x,bias):return torch.nn.functional.linear(x,module.weight,bias)


class Loaded(torch.nn.Module):
    def __init__(self,n,k):
        super().__init__();self.weight=torch.nn.Parameter(torch.ones(n,k,dtype=torch.bfloat16));self.input_size=k;self.quant_method=Method()


class Probe(unittest.TestCase):
    def test_streamed_sample_keeps_strided_bfloat16_logical_bytes(self):
        value=torch.arange(24,dtype=torch.bfloat16).reshape(4,6).T
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'sample.bin';cpu=payload(path,value,chunk_bytes=7)
            self.assertTrue(torch.equal(cpu,value));self.assertTrue(cpu.is_contiguous())
            self.assertEqual(path.read_bytes(),value.contiguous().view(torch.uint8).numpy().tobytes())
            with self.assertRaises(FileExistsError):payload(path,value)
        self.assertFalse(torch.cuda.is_initialized())

    def test_selection_retains_equivalent_names_and_reads_the_original_input_size(self):
        model=torch.nn.Module();model.a=Loaded(4,8);model.b=Loaded(4,8);model.c=Loaded(3,8);model.other=Loaded(4,16)
        rows=selection(model,['a','b','c']);self.assertEqual(len(rows),2)
        self.assertEqual(rows[0]['names'],['a','b']);self.assertIs(rows[0]['method'],model.a.quant_method)
        self.assertEqual(rows[0]['inner'],8)
        w=model.a.weight.detach().clone();x=torch.full((16,8),0.125,dtype=torch.bfloat16)
        self.assertEqual(rows[0]['method'].apply(rows[0]['module'],x,None).shape,(16,4))
        self.assertTrue(torch.equal(w,model.a.weight));self.assertFalse(torch.cuda.is_initialized())

    def test_tensor_metadata_keeps_actual_strides_and_span(self):
        value=torch.arange(24,dtype=torch.float32).reshape(4,6).T
        row=tensor_view('original',value)
        self.assertEqual((row['shape'],row['stride'],row['bytes']),([6,4],[1,6],96))
        self.assertEqual(row['address'],value.data_ptr())

    def test_generic_loader_observer_dispatch_keeps_the_original_return(self):
        import sys
        from unittest.mock import patch
        class Loader:
            def __init__(self):self.model=Loaded(3,8)
            def load_model(self):return marker
        marker=object();previous=sys.getprofile()
        with tempfile.TemporaryDirectory() as temporary:
            with patch('models.qwen3_5.probe.capture',return_value={'complete':True}) as callback:
                install(temporary,dict(method=__name__+'.Loader.load_model',attribute='model',producer='models.qwen3_5.probe.capture',
                                       directory='linears',arguments=dict(rows=16,prefixes=['model.'])))
                try:
                    loader=Loader();self.assertIs(loader.load_model(),marker);self.assertIs(sys.getprofile(),previous)
                    callback.assert_called_once_with(loader.model,Path(temporary)/'linears',rows=16,prefixes=['model.'])
                finally:sys.setprofile(previous)


if __name__=='__main__':unittest.main()
