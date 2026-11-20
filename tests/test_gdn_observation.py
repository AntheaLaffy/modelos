"""Actual decode state layout and adjacent Request boundaries, no CUDA."""
import struct,unittest
from tests.support.gdn_observation import layout,cells,preceding,prefill_probes,PREFILL_NAMES

class GdnReadout(unittest.TestCase):
    def test_prefill_probe_windows_keep_every_token_of_two_ragged_continuations(self):
        geometry=dict(layers=64,hidden=5120,intermediate=17408,packed=16384,gates=96,value=6144,query=6144,key=1024)
        work=[dict(request=4,position=125,count=1),dict(request=99,position=64,count=61),dict(request=7,position=64,count=61)]
        views=prefill_probes(work,0x400000000,geometry,64)
        self.assertEqual(len(views),28)
        self.assertEqual(views[0]['address'],0x400000000+1679616)
        self.assertEqual([(v['sequence'],v['position'],v['rows'],v['flattened_start'])for v in views[:2]],[(1,64,61,1),(2,64,61,62)])
        self.assertEqual([v['name']for v in views[::2]],list(PREFILL_NAMES))
        self.assertEqual(views[18]['bytes'],61*48*64*2)
        end=0
        for v in views:
            self.assertGreaterEqual(v['address'],end);end=v['address']+v['bytes']
        single=prefill_probes([dict(request=1,position=0,count=125)],0x400000000,geometry,64)
        self.assertEqual(len(single),14);self.assertEqual((single[0]['position'],single[0]['flattened_start'],single[0]['rows']),(61,61,64))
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
    def test_prefill_cells_use_sequence_indices_and_the_original_slot_stride(self):
        c=bytearray(80);r=bytearray(112)
        for p,at,value in [(c,16,0x10000000),(r,48,0x20000000),(c,24,0x30000000),(r,56,0x30000000),
                           (c,32,0x30001000),(c,40,0x30002000),(r,72,0x30002000),(r,80,0x30003000)]:
            struct.pack_into('<Q',p,at,value)
        struct.pack_into('<I',r,64,786432)
        args=dict(rows=2,key_heads=16,value_heads=48,key_dim=128,value_dim=128,conv_width=4,state_slots=19,mode='prefill')
        p=layout(c,r,**args)
        work=[dict(request=8,position=64,count=60),dict(request=99,position=0,count=64)]
        selected=cells(p,[7,2],work)
        self.assertEqual((selected[1]['slot'],selected[1]['views'][1]['address']),(2,0x20600000))
        self.assertEqual([v['bytes']for v in p['tables']],[2,12,24])
        self.assertEqual(cells(p,[7,2],work,selected_only=True),[selected[1]],'two state sequences are not124 flattened token rows')
        struct.pack_into('<I',r,64,786433)
        with self.assertRaises(ValueError):layout(c,r,**args)
        struct.pack_into('<I',r,64,786432);struct.pack_into('<Q',r,72,0x30002004)
        with self.assertRaises(ValueError):layout(c,r,**args)

class GdbGdnReadout(unittest.TestCase):
    def readout(self,*,prefill=False,fail=True,probe=False):
        import runpy,tempfile
        from pathlib import Path
        from types import SimpleNamespace as NS
        from unittest.mock import patch,Mock
        from tests.support import gpu_observation
        fake_gdb=NS(error=Exception,lookup_global_symbol=lambda name:object()if probe else None)
        with patch.dict('sys.modules',gdb=fake_gdb):
            readout=runpy.run_path(str(Path(__file__).with_name('observe_logits_gdb.py')))['gdn_states']
        pointer=lambda value:NS(dereference=lambda:value)
        schema=dict(data=dict(data_ptr=0x1000))
        mapping=dict(va=0x10000000,bytes=0x30000000,granule=4096,root=dict(tier=1,address=0x40000))
        work=[dict(request=99,position=130,count=1,token=321),dict(request=7,position=131,count=1,token=279)]
        current=dict(key=dict(bindings=42),batch=dict(length=2,data_ptr=work),encoding=dict(operands=dict(length=1,data_ptr=[pointer(mapping)])))
        native=dict(compiler=dict(hybrid=dict(Some={'__0':dict(model=pointer(dict(schema=schema)))})),current=dict(Some={'__0':current}))
        raw=bytearray(64);struct.pack_into('<6I',raw,40,16,48,128,128,4,17)
        conv=bytearray(80 if prefill else 88);recurrent=bytearray(112 if prefill else 96)
        ci,ri,cs,rs=(24,56,16,48)if prefill else(64,64,48,56)
        for p,at,value in [(conv,cs,0x10000000),(recurrent,rs,0x20000000),(conv,ci,0x30000000),(recurrent,ri,0x30000000)]:struct.pack_into('<Q',p,at,value)
        if prefill:
            work[:]=[dict(request=99,position=64,count=60,token=0),dict(request=7,position=0,count=64,token=0)]
            for p,at,value in [(conv,32,0x30001000),(conv,40,0x30002000),(recurrent,72,0x30002000),(recurrent,80,0x30003000)]:struct.pack_into('<Q',p,at,value)
            struct.pack_into('<I',recurrent,64,786432)
        if probe:
            from models.qwen3_5.image import HEADER
            from models.qwen3_5.specializations import OPS
            fields=[0]*16;fields[4:10]=[16,48,128,128,4,17];fields[15]=HEADER.size
            facts=[0]*18;facts[0]=OPS.index('PrefillKkt');facts[12]=64
            raw=bytearray(HEADER.pack(b'MOSHYB01',2,HEADER.size,HEADER.size+88,*fields)+struct.pack('<8sII18I',b'MOSSPC01',1,1,*facts))
            schema['data']['length']=len(raw)
        names=('_causal_conv1d_fwd_kernel','chunk_gated_delta_rule_fwd_kernel_h_blockdim64')if prefill else('_fused_qkvzba_causal_conv1d_update_contiguous_kernel','fused_recurrent_gated_delta_rule_packed_decode_kernel')
        registry=[dict(name=name,resources=dict(program=i,parameter_base=0,parameter_bytes=len(p)))for i,(name,p)in enumerate(zip(names,[conv,recurrent]),1)]
        descriptors=bytearray(384);struct.pack_into('<I',descriptors,156,2)
        restored=[]
        class Reader:
            def __init__(self,*args):self.page_cache={}
            def operand(self,address,size,mapping):
                if address==0x30000000:return struct.pack('<2i',6,3)
                if address==0x30001000:return b'\1\0'
                if address==0x30002000:return struct.pack('<3i',0,60,124)
                if address==0x30003000:return struct.pack('<3q',0,1,2)
                if fail and address>=0x20000000:raise RuntimeError('unavailable SSM observation')
                return bytes([23])*size
            def restore(self):restored.append(True)
        def parameters(push,descriptors,base,program,*args):return [dict(qmd=0,parameters=conv if program==1 else recurrent)]
        read=Mock(side_effect=lambda at,n:bytes(raw[:n]))
        stage=dict(mapping=mapping,geometry=dict(layers=64,hidden=5120,intermediate=17408,packed=16384,gates=96,value=6144,query=6144,key=1024))
        with tempfile.TemporaryDirectory()as temp,patch.dict(readout.__globals__,command_roots=lambda *args:(registry,descriptors,b'',0),hidden_stages=lambda *args:stage),patch.object(gpu_observation,'kernel_parameters',side_effect=parameters),patch.object(gpu_observation,'OperandReader',Reader):
            receipt=readout(native,read,Mock(),0x80000000,Path(temp)/'current',selected_only=not prefill,mode='prefill'if prefill else'decode')
            self.assertTrue(receipt['selector_restored']);self.assertEqual(restored,[True])
            self.assertEqual(read.call_args_list[0].args,(0x1000,64));self.assertEqual(read.call_count,2 if probe else 1)
            for view in receipt.get('prefill_observations',[]):
                self.assertEqual((Path(temp)/'current'/view['file']).stat().st_size,view['bytes'])
        return receipt
    def test_real_reader_uses_actual_schema_and_restores_selector_on_partial_read_failure(self):
        receipt=self.readout()
        self.assertFalse(receipt['observed'])
        row=receipt['rows'][0];self.assertEqual((row['work']['request'],row['slot']),(7,3))
        self.assertEqual([v['observed']for v in row['views']],[True,False])
    def test_real_prefill_reader_keeps_both_initial_and_continuation_sequences(self):
        receipt=self.readout(prefill=True,fail=False)
        self.assertTrue(receipt['observed']);self.assertEqual(receipt['layout']['mode'],'prefill')
        self.assertEqual(receipt['tables'],dict(has_initial=[1,0],indptr=[0,60,124],chunk_offsets=[0,1,2]))
        self.assertEqual([(r['work']['request'],r['work']['position'],r['work']['count'],r['slot'])for r in receipt['rows']],[(99,64,60,6),(7,0,64,3)])
    def test_real_prefill_reader_downloads_each_live_probe_without_padding(self):
        receipt=self.readout(prefill=True,fail=False,probe=True)
        self.assertTrue(receipt['observed']);self.assertNotIn('prefill_probe_error',receipt)
        self.assertEqual(receipt['prefill_chunk'],64)
        self.assertEqual(len(receipt['prefill_observations']),28)
        self.assertTrue(all(v.get('observed')for v in receipt['prefill_observations']))
        self.assertEqual([(v['sequence'],v['rows'],v['position'])for v in receipt['prefill_observations'][:2]],[(0,60,64),(1,64,0)])

if __name__=='__main__':unittest.main()
