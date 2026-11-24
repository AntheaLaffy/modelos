"""Flash encoder -> the direct Rust catalogue reader, CPU only."""
from pathlib import Path
import json,struct,subprocess,tempfile,unittest
from unittest.mock import patch
from models.flash.prompt import encode,HEADER,NATIVE_HEADER
from models.flash.weights import encode as encode_weights,draft_weights,DRAFT,GEOMETRY,ROLES,GLOBALS,BINDING_HEADER
def rotary_data(width):
    return dict(theta_scale=0x3f1a1b1c,freq_scale=0x3f800000,corr_low=0,corr_high=0,
                ext_factor=0,attn_factor=0x3f800000,max_pos=width*256,
                mrope=0,cos=0x400000+width*4096,sin=0x500000+width*4096)

def state_data(width):
    return dict(rotary=rotary_data(width),gdn_conv_offset=1024+width*16,ple_conv=0x600000+width*4096)

def weight_data(layers,width):
    geometry=dict.fromkeys((name for name,_ in GEOMETRY),1)
    geometry.update(layers=layers,n=width,head_dim=32,rope_dims=16,experts=4,top_k=2)
    tensors=[[None]*len(ROLES) for _ in range(layers)]
    tensors[0][0]=(0x2000,0,width,1,0)
    return encode_weights(tensors,[(0x1000,0,width,512,0)]*len(GLOBALS),
        [(0,1,bytes(range(16)))],geometry,eps=1e-6,rope_base=1e6,
        ple_scale=0x3d000000,attn_scale=0x3d3504f3,blocks=[(0,1,4),(12,256,144)],execution=state_data(width))

class Prompt(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory();cls.root=Path(cls.temp.name)
        subprocess.run(['cargo','build','--manifest-path','models/Cargo.toml','--example','flash-image-decoder'],check=True)
        cls.decoder=Path('/workspaces/core/mtp-build/cargo/debug/examples/flash-image-decoder')
    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()
    def data(self,chunk=128,extra=False,native_mmvq=None):
        modules=[b'original-module-one',b'original-module-two']
        entries=[(0,'base'),(0xffffffff,None),(1,'mmq'),(1,'fixup'),(0,'quantize')]
        if extra:modules.append(b'original-module-three');entries.append((2,'other'))
        return encode(modules,entries,[(42,0,64,128,256,1,16384,0,2,3)],[(4,4)],
            nv_module=0,nv_asm=1,chunk=chunk,parallel=False,weights=weight_data(3 if extra else 2,64 if extra else 32),
            native_mmvq=native_mmvq)
    def decode(self,data,expected=0):
        path=self.root/'prompt.bin';path.write_bytes(data)
        p=subprocess.run([str(self.decoder),'--prompt',str(path)],capture_output=True,text=True)
        self.assertEqual(p.returncode,expected,p.stderr)
        return json.loads(p.stdout) if expected==0 else None
    def test_two_catalogues_keep_original_modules_names_counts_and_state_bits(self):
        for chunk,extra in ((128,False),(2048,True)):
            out=self.decode(self.data(chunk,extra));width=64 if extra else 32
            self.assertEqual((out['chunk'],out['modules'],out['kernels']),(chunk,3 if extra else 2,6 if extra else 5))
            self.assertEqual(out['names'][:3],['base',None,'mmq'])
            self.assertEqual((out['layers'],out['hidden']),(3 if extra else 2,width))
            self.assertEqual(out['first_tensor'],0x2000);self.assertEqual(out['global_columns'],512)
            self.assertEqual(out['source'],bytes(range(16)).hex())
            self.assertEqual(out['state'],state_data(width))
            self.assertIsNone(out['draft'])
            self.assertIsNone(out['native_mmvq'])
            modules=[b'original-module-one',b'original-module-two']+([b'original-module-three'] if extra else [])
            self.assertEqual(out['module_bytes'],list(map(len,modules)))
            self.assertEqual(out['module_prefix'],[m[:8].hex() for m in modules])
    def test_native_mmvq_binding_preserves_plain_zero_and_library_row_values(self):
        # Typed metadata only; these are not numerical GPU references.
        native=dict(device_class=1201,rows=[(14,1,10240,0),(14,2,10240,1),
            (12,2,6144,2),(14,5,10240,4)])
        data=self.data(native_mmvq=native)
        out=self.decode(data)
        self.assertEqual(out['native_mmvq'],dict(device_class=1201,rows=[list(r) for r in native['rows']]))
        self.assertEqual(out['names'],self.decode(self.data())['names'])
        count,offset,device,reserved=NATIVE_HEADER.unpack_from(data,HEADER.size)
        for at,value in ((12,HEADER.size),(HEADER.size,count+1),(HEADER.size+4,offset+4),
                         (HEADER.size+8,0),(HEADER.size+12,1),(offset+4,9),
                         (offset+8,0),(offset+12,3)):
            with self.subTest(at=at):
                broken=bytearray(data);struct.pack_into('<I',broken,at,value);self.decode(broken,2)
        ambiguous=dict(device_class=1201,rows=[(14,1,10240,0),(14,1,10240,2)])
        self.decode(self.data(native_mmvq=ambiguous),2)
    def test_mtp_original_dense_index_and_options_reach_typed_reader(self):
        # Metadata only: no invented tensor bytes or arithmetic reference.
        n,hc,lr,kv,hd=32,2,8,32,32
        shapes=[(n,1,0),(n,n,8),(n*hc,1,0),(n,n,8),(n*hc,1,0),
                (n*hc,lr,30),(lr,n*hc,30),(n,kv,8),(n,kv,8),(hd,1,0)]
        kinds={0:'f32',8:'q8_0',30:'bf16'}
        index='\n'.join(f'{name}\t{kinds[kind]} {height} {width} {i*4096} 1024'
                        for i,(name,(width,height,kind)) in enumerate(zip(DRAFT,shapes)))
        class Pack:
            def lookup(self,path):
                assert path=='mtp/rt/dense.txt'
                return index.encode()
        class Place:
            def logical(self,offset,size):
                assert (offset,size)==(1<<30,10*4096)
                return 0x100000
        objects={'source/mtp/rt/dense.bin':dict(logical=1<<30,bytes=10*4096)}
        for hidden,rotate in ((False,False),(False,True),(True,False),(True,True)):
            args=['--unrelated','value','--mtp','/model/mtp/rt']
            if hidden:args+=['--mtp-hnorm','stream']
            tensors,flags=draft_weights(Pack(),objects,Place(),args,dict(key_transforms=['fwht'] if rotate else []))
            geometry=dict.fromkeys((name for name,_ in GEOMETRY),1)
            geometry.update(layers=1,n=n,hc=hc,lr=lr,head_dim=hd,rope_dims=16,kv_heads=1)
            weights=encode_weights([[(0x2000,0,n,1,0)]+[None]*(len(ROLES)-1)],
                [(0x1000,0,n,512,0)]*len(GLOBALS)+tensors,[],geometry,
                eps=1e-6,rope_base=1e6,ple_scale=0x3d000000,attn_scale=0x3d3504f3,
                blocks=[(8,32,34)],execution=state_data(n),draft_flags=flags)
            def prompt(w):
                return encode([b'original-a',b'original-b'],[(0,'mmq'),(0,'fixup'),(0,'quantize')],
                    [(8,0,64,128,256,1,16384,0,0,1)],[(2,2)],nv_module=0,nv_asm=1,
                    chunk=2949,parallel=False,weights=w)
            out=self.decode(prompt(weights))['draft']
            self.assertEqual((out['hidden_per_stream'],out['rotate_cache']),(hidden,rotate))
            self.assertEqual(out['tensors'],[list(t) for t in tensors])
            head=BINDING_HEADER.unpack_from(weights)
            # A wrong original tensor type or projection extent cannot be admitted.
            for offset in (head[12]+4*32+24,head[12]+5*32+16):
                broken=bytearray(weights);struct.pack_into('<I',broken,offset,99)
                self.decode(prompt(broken),2)
        self.assertEqual(draft_weights(None,None,None,[],None),([],None))
    def test_weight_producer_binds_ple_and_gdn_without_captured_addresses(self):
        from models.flash import weights
        from models.flash.state import prepare as state
        # Metadata-only pool, through the actual Placement and producer. The
        # file reader supplies an index; no tensor arithmetic/GPU is emulated.
        root=self.root/'state-weights';root.mkdir(exist_ok=True)
        raw=root/'raw.bin';raw.write_bytes(bytes(4096))
        manifest=dict(raw=str(raw),banks=[dict(allocation=1,aliases=[dict(va=0x100000)])],
            spans=[dict(allocation=1,kind='pack',logical=1<<30,bytes=65536,offset=0)])
        catalogue=root/'catalog.json'
        for n,s,hv,offset in ((32,8,4,1024),(64,16,8,8192)):
            geometry=dict.fromkeys((name for name,_ in GEOMETRY),1)
            geometry.update(layers=2,n=n,hc=2,s=s,hv=hv,conv=4,head_dim=32,rope_dims=16,experts=4,top_k=2)
            meta={'general.architecture':'flash','flash.attention.layer_norm_rms_epsilon':1e-6,'flash.rope.freq_base':1e6}
            meta.update({'flash.'+key:geometry[name] for name,key in GEOMETRY})
            names=['blk.0.hc_attn_norm.weight',*GLOBALS,'blk.1.ple_conv1d.weight']
            objects={'source/pack/dense.bin':dict(source=0,logical=1<<30,bytes=65536),
                     'source/model.gguf':dict(source=1,logical=2<<30,bytes=4096)}
            for i,name in enumerate(names):
                objects['tensor/'+name]=dict(source=1,logical=(2<<30)+i*256,bytes=256,
                    dtype=1 if name==names[-1] else 0,shape=[4,n*2] if name==names[-1] else [n,1])
            catalogue.write_text(json.dumps(dict(objects=objects)))
            source=root/'state.json'
            source.write_text(json.dumps(dict(rope=rotary_data(n),qsa=[{}],source=dict(kind='host-metadata'))))
            _,report=state(source) # No gdn_state, gdn_conv or ple_conv pointers.
            execution=report['execution']
            self.assertEqual(execution,dict(rotary=rotary_data(n)))
            kind,bits,conv_bytes,conv_file=5,0,4*n*2*2,0
            class Pack:
                def __init__(self,path):
                    assert path=='metadata-pack'
                def lookup(self,path):
                    assert path=='pack/index.txt'
                    rows=[]
                    for i,name in enumerate(names):
                        conv=name==names[-1]
                        size=conv_bytes if conv else n*4
                        rows.append(' '.join(map(str,[name,conv_file if conv else 0,kind if conv else 2,i*4096,
                            4*n*2*4 if conv and kind==3 else size,i*4096,size,
                            4 if conv else n,n*2 if conv else 1,bits if conv else 0,0,1,0,0,0,0,0,0,0])))
                    return ('  # retained index\n'+'\n'.join(rows)).encode()
            def prepare(native=False):
                with patch.object(weights,'Ext4',Pack),patch.object(weights,'metadata',return_value=meta):
                    return weights.prepare('metadata-pack',catalogue,manifest,execution={} if native else execution,
                        arguments=['--max-context','19'],native_rotary=native)
            for kind,conv_file in ((0,0),(3,1),(5,2)):
                binding,bound=prepare()
                prompt=encode([b'original-module-one',b'original-module-two'],[(0,'metadata'),(0,'fixup'),(0,'quantize')],
                    [(42,0,64,128,256,1,16384,0,0,1)],[(2,2)],
                    nv_module=0,nv_asm=1,chunk=128,parallel=False,weights=binding)
                actual=self.decode(prompt)['state']
                self.assertEqual(actual,dict(rotary=rotary_data(n),gdn_conv_offset=offset,ple_conv=0x100000+5*4096))
                self.assertEqual(bound['execution'],actual)
                self.assertEqual(execution,dict(rotary=rotary_data(n)),'caller metadata stays unchanged')
            # Native producer takes no captured execution/rotary addresses.
            binding,bound=prepare(native=True)
            prompt=encode([b'original-a',b'original-b'],[(0,'mmq'),(0,'fixup'),(0,'quantize')],
                [(8,0,64,128,256,1,16384,0,0,1)],[(2,2)],nv_module=0,nv_asm=1,
                chunk=128,parallel=False,weights=binding)
            out=self.decode(prompt)
            self.assertEqual(out['rotary_table_bytes'],19*(geometry['rope_dims']//2)*4*2)
            self.assertEqual(out['state'],bound['execution'])
            self.assertEqual(tuple(out['state']['rotary'][k] for k in ('max_pos','mrope','cos','sin')),(19,0,0,0))
            self.assertEqual(execution,dict(rotary=rotary_data(n)))
            # Offsets, including offset zero, retain availability but expose
            # no device address before the actual Tensor mapping bind.
            declared=weights.declaration(binding,[(0x100000,65536)])
            self.assertEqual(weights.BINDING_HEADER.unpack_from(declared)[1],6)
            relative_prompt=encode([b'original-a',b'original-b'],[(0,'mmq'),(0,'fixup'),(0,'quantize')],
                [(8,0,64,128,256,1,16384,0,0,1)],[(2,2)],nv_module=0,nv_asm=1,
                chunk=128,parallel=False,weights=declared)
            relative=self.decode(relative_prompt)
            self.assertEqual(relative['state']['ple_conv'],0)
            self.assertEqual(relative['rotary_table_bytes'],out['rotary_table_bytes'])
            for kind,bits,conv_bytes in ((4,0,conv_bytes),(2,0,conv_bytes*2),(0,1,conv_bytes),(5,0,conv_bytes-2)):
                with self.subTest(kind=kind,bits=bits,bytes=conv_bytes):
                    with self.assertRaisesRegex(ValueError,'original F16 dense pool'):
                        prepare()
    def test_original_source_producer_needs_no_capture_or_dense_pool(self):
        from models.flash import weights
        for width,context in ((32,19),(64,23)):
            geometry=dict.fromkeys((name for name,_ in GEOMETRY),1)
            geometry.update(layers=2,n=width,hc=2,s=8,hv=4,conv=4,head_dim=32,
                            rope_dims=16,experts=4,top_k=2)
            meta={'general.architecture':'flash','flash.attention.layer_norm_rms_epsilon':1e-6,
                  'flash.rope.freq_base':1e6}
            meta.update({'flash.'+key:geometry[name] for name,key in GEOMETRY})
            objects={'source/model.gguf':dict(source=1,logical=0,bytes=65536)}
            for i,name in enumerate(['blk.0.hc_attn_norm.weight',*GLOBALS,
                    'blk.1.ple_conv1d.weight','blk.1.attn_q.weight']):
                kind=1 if name.endswith('ple_conv1d.weight') else (8 if name.endswith('attn_q.weight') else 0)
                shape=[4,width*2] if kind==1 else [width,1]
                objects['tensor/'+name]=dict(source=1,logical=i*4096,
                    bytes=weights.tensor_bytes(kind,shape),dtype=kind,shape=shape)
            catalogue=self.root/'source-catalog.json'
            catalogue.write_text(json.dumps(dict(logical_bytes=65536,objects=objects)))
            class Pack:
                def __init__(self,path):pass
                def lookup(self,path):raise AssertionError('No captured/converted pool discovery: '+path)
            with patch.object(weights,'Ext4',Pack),patch.object(weights,'metadata',return_value=meta),\
                    patch.object(weights,'Placement',side_effect=AssertionError('No captured placement')):
                binding,report=weights.prepare('original-pack',catalogue,execution={},native_rotary=True,
                    arguments=['--max-context',str(context)])
            header=BINDING_HEADER.unpack_from(binding)
            self.assertEqual(header[1],6)
            self.assertEqual(report['from_disk'],[])
            source=report['source']
            self.assertEqual(source['raw_bytes'],0)
            self.assertTrue(all(a['va']==0 for a in source['aliases']))
            self.assertEqual(len(source['banks']),3) # two layers and globals
            expected=sorted((o['logical'],o['bytes']) for n,o in objects.items() if n.startswith('tensor/'))
            self.assertEqual(sorted((s['source'],s['bytes']) for s in source['spans']),expected)
            self.assertTrue(all(s['kind']==2 for s in source['spans']))
            # Every nonempty operand records the exact original source span.
            for offset,count in ((header[11],header[4]*header[5]),(header[12],header[6])):
                for i in range(count):
                    data,native,_,_,_,tags=weights.BINDING_WEIGHT.unpack_from(binding,offset+i*32)
                    for value,tag in ((data,tags&0xffff),(native,tags>>16)):
                        if not tag:continue
                        bank=source['banks'][tag-1]
                        spans=source['spans'][bank['first']:bank['first']+bank['count']]
                        self.assertIn(value,[s['offset'] for s in spans])
            prompt=encode([b'original-a',b'original-b'],[(0,'mmq'),(0,'fixup'),(0,'quantize')],
                [(8,0,64,128,256,1,16384,0,0,1)],[(2,2)],nv_module=0,nv_asm=1,
                chunk=2949,parallel=False,weights=binding)
            decoded=self.decode(prompt)
            self.assertEqual(decoded['first_tensor'],0)
            self.assertEqual(decoded['state']['ple_conv'],0)
            self.assertEqual(decoded['rotary_table_bytes'],context*8*4*2)

    def test_source_head_gather_preserves_opaque_rows_and_vocabulary(self):
        import io
        from models.flash.weights import Source,Reference,head_weights
        rows=[3,4,1,1,7,8,9]
        ids=struct.pack('<7i',*rows)
        # Native Q8_0 row bytes come from the existing catalogue layout.
        full=dict(logical=1024,bytes=340,shape=[32,10],dtype=8,source=1)
        objects={'tensor/output.weight':full,
                 'source/model.gguf':dict(logical=0,source=1),
                 'source/mtp/draft_vocab.bin':dict(logical=2048,bytes=len(ids),source=2)}
        class Pack:
            def lookup(self,path):
                self_path='mtp/draft_vocab.bin'
                assert path==self_path
                return ids
            def file_range(self,*args):raise AssertionError('No raw head-content search')
        source=Source(4096)
        result=head_weights(Pack(),objects,source,['--mtp','/model/mtp'])
        self.assertIsInstance(result[1][1],Reference)
        descriptor=source.description()
        subset=descriptor['banks'][result[1][1].alias]
        spans=descriptor['spans'][subset['first']:subset['first']+subset['count']]
        self.assertEqual([(s['offset'],s['bytes'],s['source']) for s in spans],
                         [(0,68,1024+3*34),(68,34,1024+34),(102,34,1024+34),(136,102,1024+7*34)])
        original=bytes(range(256))*16
        gathered=bytearray(len(rows)*34)
        for span in spans:
            at,size,start=(span[k] for k in ('offset','bytes','source'))
            gathered[at:at+size]=original[start:start+size]
        self.assertEqual(gathered,b''.join(original[1024+r*34:1024+(r+1)*34] for r in rows))
        # The actual initializer stores the same opaque rows once. Its one
        # payload span preserves bank/reference numbering and row ordering.
        payload=io.BytesIO(b'prefix')
        payload.seek(0,2)
        compact=Source(4096,payload)
        reference=compact.gather(full,ids,lambda at,n:original[at:at+n])
        view=compact.description()
        self.assertEqual(view['spans'],[dict(offset=0,bytes=len(gathered),source=4096,kind=1)])
        self.assertEqual(payload.getvalue()[4096:],gathered)
        self.assertEqual(view['raw_bytes'],4096+len(gathered))
        self.assertEqual(reference.offset,0)
        with self.assertRaisesRegex(ValueError,'outside full output head'):
            Source(4096).gather(full,struct.pack('<i',10))

    def test_native_rotary_tables_and_mtp_flags_reach_the_typed_reader(self):
        from kernels.capture.rotary import tables,configuration
        metadata={'general.architecture':'flash','flash.rope.freq_base':1e6,
            'flash.rope.scaling.type':'yarn','flash.rope.scaling.factor':4}
        self.assertEqual(configuration(['--max-context','19','--rope-scaling','none'],metadata),
            (19,0,[1e6,1,0,262144,0,1,32,1]))
        for arguments in (['--max-context','19','--rope-scaling','none'],
                ['--max-context','23','--rope-scaling','linear','--rope-scale','2'],
                ['--max-context','31']):
            rotary,payload=tables(arguments,metadata,16)
            geometry=dict.fromkeys((name for name,_ in GEOMETRY),1)
            geometry.update(layers=1,n=32,hc=2,lr=8,head_dim=32,rope_dims=16)
            for flags in (None,0,3):
                globals_=[(0x1000,0,32,512,0)]*len(GLOBALS)
                if flags is not None:
                    shapes=[(32,1,0),(32,32,8),(64,1,0),(32,32,8),(64,1,0),
                        (64,8,30),(8,64,30),(32,32,8),(32,32,8),(32,1,0)]
                    globals_ += [(0x10000+i*4096,0x10000+i*4096 if k==8 else 0,n,m,k) for i,(n,m,k) in enumerate(shapes)]
                binding=encode_weights([[(0x2000,0,32,1,0)]+[None]*(len(ROLES)-1)],
                    globals_,[],geometry,eps=1e-6,rope_base=1e6,ple_scale=0x3d000000,attn_scale=0x3d3504f3,
                    blocks=[(8,32,34)],execution=dict(rotary=rotary,gdn_conv_offset=1024,ple_conv=0x600000),
                    draft_flags=flags,rotary_table=payload)
                def prompt(w):
                    return encode([b'original-a',b'original-b'],[(0,'mmq'),(0,'fixup'),(0,'quantize')],
                        [(8,0,64,128,256,1,16384,0,0,1)],[(2,2)],nv_module=0,nv_asm=1,
                        chunk=128,parallel=False,weights=w)
                out=self.decode(prompt(binding))
                self.assertEqual(out['rotary_table_bytes'],len(payload))
                self.assertEqual(out['state']['rotary'],rotary)
                self.assertEqual(out['draft'] is None,flags is None)
                if flags is not None:
                    self.assertEqual((out['draft']['hidden_per_stream'],out['draft']['rotate_cache']),
                        (bool(flags&1),bool(flags&2)))
                # Typed payload must have its full extent and no nominal VAs.
                h=BINDING_HEADER.unpack_from(binding)
                for offset,value in ((16,len(binding)-4),(h[-1]+40,0x8000),(h[-1]+24,rotary['max_pos']+1)):
                    wrong=bytearray(binding);struct.pack_into('<I',wrong,offset,value)
                    self.decode(prompt(wrong),2)

    def test_bad_extents_roles_and_rows_are_refused(self):
        data=self.data();header=HEADER.unpack_from(data)
        for at,value in ((8,1),(12,79),(24,0xffffffff),(28,0xffffffff),(40,0),
            (60,len(data)+8),(64,2),(76,2),(HEADER.size,0xffffffff),(header[9]+4,0xffffffff),(header[10]+32,1)):
            with self.subTest(at=at):
                broken=bytearray(data);struct.pack_into('<I',broken,at,value);self.decode(broken,2)
        self.decode(data[1:],2)
    def test_weight_geometry_and_schema_mismatch_are_refused(self):
        data=self.data();head=HEADER.unpack_from(data);weight_at=head[-2];weights=BINDING_HEADER.unpack_from(data,weight_at)
        for at,value in [(8,1),(weight_at+8,2),(weight_at+24,0xffffffff),(weight_at+28,len(ROLES)+1),
            (weight_at+32,0),(weight_at+40,0),(weight_at+44,1),(weight_at+68,weights[-1]+8),
            (weight_at+weights[-1]+24,0),(weight_at+weights[-1]+28,1),(weight_at+weights[-1]+56,0),
            (weight_at+weights[-1]+64,1),(weight_at+weights[10],3),
            (weight_at+weights[10]+len(GEOMETRY)*4,0x7f800001),(weight_at+weights[11]+28,1)]:
            with self.subTest(at=at):
                broken=bytearray(data);struct.pack_into('<I',broken,at,value);self.decode(broken,2)
        for version in (1,2,3,4):
            broken=bytearray(data);struct.pack_into('<I',broken,8,version);self.decode(broken,2)
