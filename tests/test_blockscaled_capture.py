# SPDX-License-Identifier: MIT
import unittest
from models.qwen3_5.blockscaled import arguments,ranges


class OriginalBlockscaledMetadata(unittest.TestCase):
    def test_nested_template_arguments_preserve_inner_commas(self):
        self.assertEqual(arguments('outer<alpha<x,y>, tuple<int, C<1>>, void>', 'outer'),
                         ['alpha<x,y>','tuple<int, C<1>>','void'])
        with self.assertRaises(ValueError):arguments('outer<alpha<int>', 'outer')

    def test_only_source_live_fields_survive_padding_and_unused_workspace(self):
        layout=dict(parameter_bytes=2304,dynamic_fields=[dict(offset=300,bytes=8)])
        layout.update({name:dict(offset=at,bytes=n) for name,at,n in [
            ('mode',0,4),('problem_shape',4,16),('mainloop.tma_transaction_bytes',1192,4),
            ('mainloop.tma_transaction_bytes_mk',1196,4),('mainloop.tma_transaction_bytes_nk',1200,4),
            ('epilogue.tma_transaction_bytes',1920,4),('epilogue.thread.op_0.scalar_ptrs',1288,8),
            ('scheduler.blocks_per_problem_',2168,8),('hw_info.sm_count',2052,4),
            ('descriptor_a',128,128),('descriptor_b',384,128),('descriptor_sfa',640,128),
            ('descriptor_sfb',896,128),('descriptor_d',1664,128),
            ('workspace',2208,8),('epilogue.tma_load_c',1408,256),('mainloop',128,1152)]})
        selected={i for at,n in ranges(layout) for i in range(at,at+n)}
        self.assertTrue(set(range(128,256))<=selected)
        self.assertTrue(set(range(300,308))<=selected)
        self.assertFalse(selected & set(range(1408,1664)))
        self.assertFalse(selected & set(range(2208,2216)))
        self.assertFalse(selected & set(range(256,300)))
        layout['dynamic_fields']=[dict(offset=2300,bytes=8)]
        with self.assertRaises(ValueError):ranges(layout)


if __name__=='__main__':unittest.main()
