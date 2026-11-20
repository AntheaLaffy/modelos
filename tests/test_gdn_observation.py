"""Actual decode state layout and adjacent Request boundaries, no CUDA."""
import struct,unittest
from tests.support.gdn_observation import layout,cells,preceding

class GdnReadout(unittest.TestCase):
    def plan(self):
        c=bytearray(88);r=bytearray(96)
        struct.pack_into('<Q',c,48,0x10000000);struct.pack_into('<Q',r,56,0x20000000)
        struct.pack_into('<Q',c,64,0x30000000);struct.pack_into('<Q',r,64,0x30000000)
        return layout(c,r,rows=2,key_heads=16,value_heads=48,key_dim=128,value_dim=128,conv_width=4,state_slots=17)
    def test_state_slot_comes_from_indices_and_current_output_row_is_separate(self):
        p=self.plan();work=[dict(request=99,position=130,count=1,token=321),dict(request=7,position=131,count=1,token=279)]
        rows=cells(p,[6,3],work)
        self.assertEqual([(r['work']['request'],r['slot'])for r in rows],[(99,6),(7,3)])
        self.assertEqual(rows[1]['views'][0]['address'],0x10000000+3*61440)
        self.assertEqual(rows[1]['views'][1]['address'],0x20000000+3*3145728)
        self.assertEqual([v['bytes']for v in rows[1]['views']],[61440,3145728])
        self.assertEqual(cells(p,[6,3],work,selected_only=True),[rows[1]])
        self.assertIn('unavailable',cells(p,[6,-1],work)[1])
        self.assertEqual(cells(p,[6,-1],work[:1],selected_only=True),[],'padded tail is no actual Request')
    def test_previous_state_requires_actual_request_slot_and_position_adjacency(self):
        p=self.plan();prev=cells(p,[6,3],[dict(request=7,position=130,count=1,token=321),dict(request=99,position=129,count=1,token=39)])
        current=cells(p,[3,6],[dict(request=99,position=130,count=1,token=321),dict(request=7,position=131,count=1,token=279)])
        self.assertIs(preceding(prev,current[0]),prev[1])
        self.assertIs(preceding(prev,current[1]),prev[0])
        with self.assertRaises(ValueError):preceding(prev,[dict(current[0],slot=8)][0])
        with self.assertRaises(ValueError):preceding(prev,[dict(current[0],work=dict(request=99,position=132,count=1))][0])
        with self.assertRaises(ValueError):preceding(prev+prev,current[0])
        self.assertIs(preceding(prev,current[0],[dict(batch=[dict(request=7)])]),prev[1])
        with self.assertRaises(ValueError):preceding(prev,current[0],[dict(batch=[dict(request=99)])])
        with self.assertRaises(ValueError):preceding(prev,current[0],[dict(error='unknown hidden Program')])
    def test_original_abi_geometry_and_index_extent_are_needed_before_readout(self):
        with self.assertRaises(ValueError):layout(bytes(87),bytes(96),rows=2,key_heads=16,value_heads=48,key_dim=128,value_dim=128,conv_width=4,state_slots=17)
        with self.assertRaises(ValueError):cells(self.plan(),[3],[])

class GdbGdnReadout(unittest.TestCase):
    def test_real_reader_uses_actual_schema_and_restores_selector_on_partial_read_failure(self):
        import runpy,tempfile
        from pathlib import Path
        from types import SimpleNamespace as NS
        from unittest.mock import patch,Mock
        from tests.support import gpu_observation
        fake_gdb=NS(error=Exception)
        with patch.dict('sys.modules',gdb=fake_gdb):
            readout=runpy.run_path(str(Path(__file__).with_name('observe_logits_gdb.py')))['gdn_states']
        pointer=lambda value:NS(dereference=lambda:value)
        schema=dict(data=dict(data_ptr=0x1000))
        mapping=dict(va=0x10000000,bytes=0x30000000,granule=4096,root=dict(tier=1,address=0x40000))
        work=[dict(request=99,position=130,count=1,token=321),dict(request=7,position=131,count=1,token=279)]
        current=dict(key=dict(bindings=42),batch=dict(length=2,data_ptr=work),encoding=dict(operands=dict(length=1,data_ptr=[pointer(mapping)])))
        native=dict(compiler=dict(hybrid=dict(Some={'__0':dict(model=pointer(dict(schema=schema)))})),current=dict(Some={'__0':current}))
        raw=bytearray(64);struct.pack_into('<6I',raw,40,16,48,128,128,4,17)
        conv=bytearray(88);recurrent=bytearray(96)
        for p,at,value in [(conv,48,0x10000000),(recurrent,56,0x20000000),(conv,64,0x30000000),(recurrent,64,0x30000000)]:struct.pack_into('<Q',p,at,value)
        registry=[dict(name=name,resources=dict(program=i,parameter_base=0,parameter_bytes=len(p)))for i,name,p in [(1,'_fused_qkvzba_causal_conv1d_update_contiguous_kernel',conv),(2,'fused_recurrent_gated_delta_rule_packed_decode_kernel',recurrent)]]
        descriptors=bytearray(384);struct.pack_into('<I',descriptors,156,2)
        restored=[]
        class Reader:
            def __init__(self,*args):self.page_cache={}
            def operand(self,address,size,mapping):
                if address==0x30000000:return struct.pack('<2i',6,3)
                if address>=0x20000000:raise RuntimeError('unavailable SSM observation')
                return bytes([23])*size
            def restore(self):restored.append(True)
        def parameters(push,descriptors,base,program,*args):return [dict(qmd=0,parameters=conv if program==1 else recurrent)]
        read=Mock(return_value=bytes(raw))
        with tempfile.TemporaryDirectory()as temp,patch.dict(readout.__globals__,command_roots=lambda *args:(registry,descriptors,b'',0)),patch.object(gpu_observation,'kernel_parameters',side_effect=parameters),patch.object(gpu_observation,'OperandReader',Reader):
            receipt=readout(native,read,Mock(),0x80000000,Path(temp)/'current',selected_only=True)
            self.assertFalse(receipt['observed']);self.assertTrue(receipt['selector_restored'])
            row=receipt['rows'][0];self.assertEqual((row['work']['request'],row['slot']),(7,3))
            self.assertEqual([v['observed']for v in row['views']],[True,False]);self.assertEqual(restored,[True])
            read.assert_called_once_with(0x1000,64)

if __name__=='__main__':unittest.main()
