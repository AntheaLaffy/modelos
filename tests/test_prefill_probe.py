# SPDX-License-Identifier: MIT
import unittest
import torch
from models.qwen3_5.prefill_probe import geometry,split

class Probe(unittest.TestCase):
    def test_original_loaded_geometry_keeps_convolved_qkv_views_strided(self):
        class Original(torch.nn.Module):
            num_k_heads=16;num_v_heads=48;head_k_dim=128;head_v_dim=128
        class Model:
            def named_modules(self):return [('model.layers.0.linear_attn',Original())]
        shape=geometry(Model());source=torch.arange(3*10240,dtype=torch.float32).reshape(3,10240)
        q,k,v=split(source,shape)
        self.assertEqual([list(t.shape) for t in (q,k,v)],[[3,16,128],[3,16,128],[3,48,128]])
        self.assertEqual([t.stride() for t in (q,k,v)],[(10240,128,1)]*3)
        self.assertTrue(all(not t.is_contiguous() for t in (q,k,v)))
        self.assertEqual([t.data_ptr()-source.data_ptr() for t in (q,k,v)],[0,8192,16384])
        self.assertTrue(torch.equal(torch.cat([t.flatten(1) for t in (q,k,v)],dim=1),source))
        with self.assertRaises(ValueError):split(source[:,:-1],shape)
        self.assertFalse(torch.cuda.is_initialized())

if __name__=='__main__':unittest.main()
