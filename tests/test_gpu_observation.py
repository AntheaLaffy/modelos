"""CPU checks for the read-only debugger decoder, not GPU math or MMU proof."""
import struct
import unittest
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import Mock, patch
from eval.observe_logits import gpu_bar0,Observation as GuestObservation
from tests.support.gpu_observation import top_values,translate,program_values,fault_values,kernel_parameters,sampled_product,hybrid_operand_views,hybrid_logit_shape,hybrid_stage_row,work_values,OperandReader,DIRECT


class Observation(unittest.TestCase):
    def test_flat_b16_cast_keeps_vocabulary_and_first_row_argmax_separate(self):
        raw=bytearray(48);struct.pack_into('<II',raw,8,64,64);struct.pack_into('<I',raw,24,64)
        operands=dict(vocabulary=4,quantization=dict(batches=1,rows=16))
        shape=hybrid_logit_shape(raw,operands)
        self.assertEqual((shape['vocabulary'],shape['logit_rows'],shape['cast_elements']),(4,16,64))
        values=[0.,1.,9.,2.]+[100.]*60;cast=struct.pack('<64f',*values)
        self.assertEqual(top_values(cast[:shape['vocabulary']*4],2,[])['first_maximal'],2)
        self.assertEqual(top_values(cast,2,[])['first_maximal'],4,'whole flattened cast chooses another Request')
        operands['quantization']['rows']=1
        with self.assertRaisesRegex(ValueError,'head shape'):hybrid_logit_shape(raw,operands)

    def test_original_work_slice_identifies_prefill_tail_and_decode_sink(self):
        rows=[dict(request=3,position=0,count=64,token=0),dict(request=8,position=64,count=61,token=0)]
        work=work_values(dict(data_ptr=rows,length=2))
        selected=hybrid_stage_row(work,128,16)
        self.assertEqual((selected['stage_row'],selected['stage_position'],selected['stage_work']['request']),(124,124,8))
        self.assertEqual(selected['logits_work']['request'],3)
        single=[dict(request=9,position=124,count=1,token=0)]
        self.assertEqual(hybrid_stage_row(single,128,1)['mode'],'prefill','count1 does not turn EXTEND into Decode')
        decode=[dict(request=i+1,position=125,count=1,token=17) for i in range(16)]
        full=hybrid_stage_row(decode,16,16)
        self.assertEqual((full['stage_row'],full['stage_work']['request'],full['logits_work']['request']),(15,16,1))
        partial=hybrid_stage_row(decode[:2],16,16)
        self.assertIsNone(partial['stage_work']);self.assertIsNone(partial['stage_position'])
        self.assertIn('sink',partial['unavailable_reason'])
        hidden=hybrid_stage_row(work,0)
        self.assertEqual(hidden['stage_position'],124);self.assertIsNone(hidden['logits_work'])

    def test_operand_reader_preserves_selector_across_vram_windows_and_bounds(self):
        selector=[37];writes=[];bar=DIRECT+0x80000000
        def write(at,raw):
            self.assertEqual(at,bar+0x10fd40)
            selector[0]=struct.unpack('<I',raw)[0];writes.append(selector[0])
        def read(at,size):
            if at==bar+0x10fd40:return struct.pack('<I',selector[0])
            self.assertGreaterEqual(at,bar+0x700000)
            offset=at-(bar+0x700000)
            return bytes(((selector[0]*65536+offset+i)&255) for i in range(size))
        reader=OperandReader(read,write,0x80000000)
        mapping=dict(va=0x100000,bytes=8192)
        with patch('tests.support.gpu_observation.translate',side_effect=lambda va,m,w:(1,0x1fff8+va-m['va'],4096)):
            self.assertEqual(reader.operand(mapping['va'],32,mapping),bytes(range(248,256))+bytes(range(24)))
            with self.assertRaisesRegex(ValueError,'exceeds'):
                reader.operand(mapping['va']+8191,2,mapping)
        reader.restore()
        self.assertEqual(writes,[1,2,37]);self.assertEqual(selector[0],37)

    def test_hidden_stage_geometry_needs_no_logits_or_sample_product(self):
        import runpy
        fake=SimpleNamespace(lookup_global_symbol=lambda name:1)
        schema=dict(directory=dict(header=dict(layers=64,hidden=5120,intermediate=17408,query_heads=24,kv_heads=4,head_dim=256)),data=dict(data_ptr=0x2000))
        pointer=lambda value:SimpleNamespace(dereference=lambda:value)
        mapping=dict(va=0x300000,bytes=2<<20,granule=4096,root=dict(tier=1,address=0x400000))
        native=dict(compiler=dict(hybrid=dict(Some={'__0':dict(model=pointer(dict(schema=schema)),workspace=dict(mapping=pointer(mapping)))})))
        with patch.dict('sys.modules',gdb=fake):
            observer=runpy.run_path(str(Path(__file__).with_name('observe_logits_gdb.py')))
        raw=bytearray(56);struct.pack_into('<4I',raw,40,16,48,128,128)
        read=Mock(return_value=bytes(raw))
        result=observer['hidden_stages'](native,read)
        read.assert_called_once_with(0x2000,56)
        self.assertEqual(result['mapping']['root_address'],0x400000)
        self.assertEqual(len(result['views']),146)
        self.assertEqual(result['views'][4]['bytes'],32768)
        self.assertEqual(result['views'][136]['source_name'],'model.layers.63.residual')
        self.assertEqual(result['views'][138]['bytes'],28672)
        self.assertEqual(result['views'][-1]['source_name'],'model.layers.3.mlp.act_fn.output')
        self.assertEqual(result['views'][-1]['address']+result['views'][-1]['bytes']-mapping['va'],1679616)
        self.assertNotIn('logits_address',result)
        fake.lookup_global_symbol=lambda name: None if 'ATTENTION_OBSERVATION' in name else 1
        legacy=observer['hidden_stages'](native,read)
        self.assertEqual(len(legacy['views']),137)
        self.assertNotIn('query',legacy['geometry'])

    def test_original_embedding_and_head_quantizer_views_keep_relocated_addresses(self):
        embedding=bytearray(672)
        struct.pack_into('<Q',embedding,216,0x80000000)
        struct.pack_into('<QI',embedding,432,0x90000000,1)
        struct.pack_into('<I',embedding,656,5120)
        struct.pack_into('<Q',embedding,664,248320)
        for layout,sf_bytes in ((0,40960),(1,2560),(2,320)):
            quant=struct.pack('<4I4QI',1,1,5120,5120,
                0xa0000000,0xb0000000,0xc0000000,0xd0000000,layout)
            views=hybrid_operand_views(embedding,quant)
            self.assertEqual((views['rows'],views['hidden'],views['vocabulary']),(1,5120,248320))
            self.assertEqual(views['embedding_weight'],0x80000000)
            self.assertEqual([(v['address'],v['bytes']) for v in views['views']],
                [(0x90000000,8),(0xa0000000,10240),(0xc0000000,2560),
                 (0xd0000000,sf_bytes),(0xb0000000,4)])
        # An original null global scale means one; no nonexistent pointer is read.
        quant=struct.pack('<4I4QI',1,16,17408,17408,1,0,2,3,0)
        views=hybrid_operand_views(embedding,quant)
        self.assertEqual(len(views['views']),4)
        self.assertEqual(views['views'][3]['bytes'],128*1088)
        with self.assertRaises(ValueError):hybrid_operand_views(embedding[:-1],quant)
        with self.assertRaises(ValueError):hybrid_operand_views(embedding,quant[:-1])

    def test_sampled_product_skips_hidden_prompt_retirements(self):
        hidden=dict(encoding=dict(product=dict(Hidden={'__0':0x1000})))
        sampled=dict(encoding=dict(product=dict(Tokens={'__0':0x2000})))
        self.assertIsNone(sampled_product(hidden))
        self.assertEqual(sampled_product(sampled),0x2000)

    def test_original_cast_bank_is_found_across_chained_and_ce_separated_roots(self):
        base=0x40000000
        descriptors=bytearray(8192)
        def qmd(at, program, cb0, child=0):
            bits=0
            for hi,lo,value in ((471,468,5),(1076,1024,program>>4),
                                (1394,1344,cb0>>6),(336,336,int(bool(child))),
                                (415,384,child>>8)):
                bits |= value << lo
            descriptors[at:at+384]=bits.to_bytes(384,'little')
        qmd(0,0x10000000,base+1024,base+512)
        qmd(512,0x20000000,base+1536)
        qmd(4096,0x30000000,base+6144)
        args=struct.pack('<QIIQIIQQ',0x80000000,248320,248320,0x90000000,248320,0,0,0)
        descriptors[1536+896:1536+896+48]=args
        # Root packet, unrelated CE packet, second root. Its CB0 is not the cast's.
        push=struct.pack('<7I',0x200120ad,base>>8,0x20020100,3,4,
                         0x200120ad,(base+4096)>>8)
        found=kernel_parameters(push,descriptors,base,0x20000000,896,48)
        self.assertEqual(found,[dict(qmd=base+512,cb0=base+1536,parameters=args)])
        self.assertEqual(kernel_parameters(push,descriptors,base,0x70000000,896,48),[])

    def test_original_command_bank_bounds_and_cycles_are_observation_errors(self):
        base=0x40000000
        bits=(5<<468)|(1<<336)|((base>>8)<<384)
        descriptors=bits.to_bytes(384,'little')
        push=struct.pack('<2I',0x200120ad,base>>8)
        with self.assertRaisesRegex(ValueError,'cycle'):
            kernel_parameters(push,descriptors,base,0x1000,896,48)
        with self.assertRaisesRegex(ValueError,'Truncated'):
            kernel_parameters(push[:4],descriptors,base,0x1000,896,48)
        with self.assertRaisesRegex(ValueError,'outside'):
            kernel_parameters(push,descriptors[:300],base,0x1000,896,48)

    def test_nonreplayable_fault_retains_address_engine_and_original_dma_words(self):
        vf=0xb80000; physical=0x470000000
        regs={vf+0x3080:0x12345002,vf+0x3084:9,vf+0x3088:0x12345241,
            vf+0x308c:4,vf+0x3090:0x80010002,vf+0x3094:1<<11,
            vf+0x3000:(physical&0xffffffff)|5,vf+0x3004:physical>>32,
            vf+0x3008:0,vf+0x300c:1,vf+0x3010:0x80000010}
        # Same C369 word layout used by the original core fault decoder.
        words=[0xdeadb200,0x12,0xcdef0003,0x23,0x456,0x789,0x100,0x80000002]
        raw=struct.pack('<8I',*words);read=Mock(return_value=raw)
        result=fault_values(lambda offset:regs.get(offset,0),read)
        self.assertEqual((result['address'],result['instance'],result['engine']),
            (0x912345000,0x412345000,0x41))
        self.assertEqual((result['fault_type'],result['access_type'],result['info_valid']),(2,1,True))
        latest=result['buffers'][0]['latest']
        self.assertEqual((latest['address'],latest['instance'],latest['engine']),
            (0x23cdef0000,0x12deadb000,0x100))
        self.assertEqual(latest['words'],words);self.assertEqual(latest['raw'],raw.hex())
        read.assert_called_once_with(physical,32)
        self.assertIn('observation_error',result['buffers'][1])

    def test_fault_buffer_wrap_and_unreadable_dma_preserve_register_evidence(self):
        vf=0xb80000
        regs={vf+0x3000:0x2005,vf+0x300c:0,vf+0x3010:4}
        read=Mock(side_effect=OSError('original DMA alias unavailable'))
        result=fault_values(lambda offset:regs.get(offset,0),read)
        read.assert_called_once_with(0x2000+3*32,32)
        self.assertEqual(result['buffers'][0]['registers']['size'],4)
        self.assertIn('DMA alias unavailable',result['buffers'][0]['observation_error'])
        self.assertFalse(result['info_valid'])

    def test_equal_maxima_and_unequal_candidates_are_reported(self):
        data=struct.pack('<5f',-2,4,1,4,3)
        result=top_values(data,3,[1,3])
        self.assertEqual(result['top_two'],[dict(token=1,value=4),dict(token=3,value=4)])
        self.assertEqual(result['first_maximal'],1)
        self.assertEqual(result['sampled_token'],3)
        self.assertEqual(result['gap'],0)
        result=top_values(struct.pack('<3f',2,3,3.125),2,[1,2])
        self.assertEqual(result['gap'],.125)
        self.assertEqual(result['first_maximal'],2)

    def test_current_program_uses_its_typed_copy_slot_and_retained_dependencies(self):
        current=dict(reused=True,encoding=dict(root=0x1000,kernels=438,roots=1,copies=3,
            input=dict(Some={'__0':dict(at=23)})),storage=dict(push_words=dict(data_ptr=0x2000)))
        words=[0]*23
        words[1]=0xcab5;words[3:7]=[1,0x3000,2,0x4000]
        words[8]=5304;words[12:15]=[3,0x5000,7]
        def read(address,count):
            self.assertEqual((address,count),(0x2000+23*4,92))
            return struct.pack('<23I',*words)
        result=program_values(current,read)
        self.assertTrue(result['encoding_reused'])
        self.assertEqual(result['program']['roots'],1)
        self.assertEqual(result['metadata_publication'],dict(command_cpu=0x2000+92,
            engine_class=0xcab5,source=0x100003000,destination=0x200004000,
            bytes=5304,release=0x300005000,value=7))

    def test_missing_program_debug_fields_do_not_raise(self):
        result=program_values({},Mock(side_effect=AssertionError('no memory read')))
        self.assertIn('program_observation_error',result)

    def test_original_large_and_small_leaf_mapping_decode(self):
        va=0x1000000000
        words={}
        table=0x1000
        for depth,shift in enumerate((56,47,38,29)):
            slot=table+((va>>shift)&(1 if depth==0 else 511))*8
            child=0x2000+depth*4096
            words[slot]=child|4|0x10
            table=child
        pd0=table+((va>>21)&255)*16
        mapping=dict(va=va,bytes=2<<20,granule=2<<20,root_tier=0,root_address=0x1000)
        words[pd0]=0x800000|1;words[pd0+8]=0
        self.assertEqual(translate(va+8197,mapping,lambda tier,at:words[at]),(1,0x802005,2<<20))
        words[pd0]=0;words[pd0+8]=0x6000|4|0x10
        words[0x6000+2*8]=0x900000|1|4|8
        mapping['granule']=4096
        self.assertEqual(translate(va+8197,mapping,lambda tier,at:words[at]),(0,0x900005,4096))
        with self.assertRaises(ValueError):translate(va-1,mapping,lambda *_:self.fail('out-of-range read'))

    def test_actual_pci_gpu_resource_is_distinct_from_audio_and_bar1(self):
        gpu=dict(id=dict(vendor=0x10de),regions=[dict(bar=0,type='memory',address=0x80000000,size=0x4000000),
            dict(bar=1,type='memory',address=0x380000000000,size=32<<30)])
        audio=dict(id=dict(vendor=0x10de),regions=[dict(bar=0,type='memory',address=0x90000000,size=16384)])
        self.assertEqual(gpu_bar0([dict(devices=[gpu,audio])]),0x80000000)
        with self.assertRaises(ValueError):gpu_bar0([audio])

    def test_unavailable_debugger_is_a_record_not_a_request_gate(self):
        vm=SimpleNamespace(qmp=Mock(side_effect=OSError('debugger unavailable')))
        with tempfile.TemporaryDirectory() as temporary:
            called=False
            with GuestObservation(vm,Path(temporary),dict(boundary='host only'),100) as observation:
                called=True
            self.assertTrue(called)
            self.assertFalse(observation.receipt['observed'])
            self.assertIn('debugger unavailable',observation.receipt['error'])
            self.assertTrue((Path(temporary)/'logits-observation/result.json').exists())


if __name__=='__main__':unittest.main()
