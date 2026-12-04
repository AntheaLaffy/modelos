"""Actual encoder and attach path retain one physical Flash weight pack."""
from pathlib import Path
import json,os,struct,subprocess,tempfile,unittest,zlib
from unittest.mock import patch
from kernels.capture.image.flash_parts import prepare,HEADER
from tests.support.flash_image import encode,source_catalog,programs,tensors
from kernels.capture.image.disk import prepare as boot_disk
from kernels.capture.image.model_disk import source_input,attach_all
from kernels.capture.image.flash_descriptor import CONTEXT_FIELDS

def inputs(root,physical=512):
    pack=root/'pack.raw'
    with pack.open('wb') as stream:stream.write(bytes(512)+b'weights');stream.truncate(1<<20)
    catalog=source_catalog(1<<20,physical);prefix=b'original'+catalog
    init=root/'init.bin';footer=encode(payload_bytes=len(prefix),name='Flash',context=8192,vocab=100,
        programs=programs(),data=tensors(0x100000),controls=tensors(0x200000),catalog=dict(offset=8,bytes=len(catalog)))
    init.write_bytes(prefix+footer);code=root/'programs.bin';code.write_bytes(b'program'+bytes(4096-7))
    return pack,code,init

class StagingPolicy(unittest.TestCase):
    def test_program_producer_defaults_to_composition_and_preserves_explicit_capture(self):
        from kernels.capture.image.flash_descriptor import ROOT, GRAPH_HEADER
        for producer, expected in ((None, 0), ('composition', 0), ('captured', 1)):
            graphs = dict(templates=[])
            if producer is not None:
                graphs['producer'] = producer
            footer = encode(payload_bytes=4096, name='Flash', context=8192, vocab=100,
                            programs=None, data=tensors(0x100000), controls=None, graphs=graphs)
            root = ROOT.unpack_from(footer)
            self.assertEqual(GRAPH_HEADER.unpack_from(footer, root[15])[3], expected)

    def test_capture_patch_point_is_an_explicit_template_field(self):
        from kernels.capture.image.flash_descriptor import _graphs, GRAPH_HEADER, GRAPH
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'opaque.bin';path.write_bytes(bytes(392))
            template=dict(kind=0,rows=1,qmd_offset=0,qmds=1,counters=[],fences=[],
                          fence_of=[],waits=[],ranks=[0],publications=[],patch_before=1)
            source=dict(payload=str(path),payload_bytes=392,
                        context=dict.fromkeys(CONTEXT_FIELDS,0),templates=[template])
            for point in (0,1,0xffffffff):
                template['patch_before']=point
                blob=_graphs(source,0,None,None,392)
                table=GRAPH_HEADER.unpack_from(blob)[1]
                self.assertEqual(GRAPH.unpack_from(blob,table)[3],point)

    def test_publication_keeps_flash_staging_and_accepts_explicit_release(self):
        from kernels.capture.image.flash_descriptor import ROOT, DATA_SOURCE, DATA_BANK
        for keep in (None, False, True):
            data = tensors(0x100000)
            if keep is not None:
                data['banks'][0]['keep_staging'] = keep
            footer = encode(payload_bytes=4096, name='Flash', context=8192, vocab=100,
                            programs=None, data=data, controls=None, graphs=dict(templates=[]))
            root = ROOT.unpack_from(footer)
            bank = DATA_BANK.unpack_from(footer, root[13] + DATA_SOURCE.size)
            self.assertEqual(bank[-1], 0 if keep is False else 1)


class FlashParts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build=subprocess.run(['cargo','build','--manifest-path','models/Cargo.toml','--example','flash-image-decoder',
                              '--message-format=json'],check=True,capture_output=True,text=True)
        cls.decoder=next(Path(row['executable']) for line in build.stdout.splitlines()
                         if (row:=json.loads(line)).get('target',{}).get('name')=='flash-image-decoder'
                         and row.get('executable'))
        # Retain this inode while the shared Cargo slot is reused.
        cls._decoder = cls.decoder.open('rb')
        cls.decoder = Path(f'/proc/{os.getpid()}/fd/{cls._decoder.fileno()}')

    @classmethod
    def tearDownClass(cls):
        cls._decoder.close()

    def test_registered_model_factory_admits_typed_live_without_captured_append_sites(self):
        from tools.paths import paths
        from kernels.capture.image.flash_descriptor import ROOT,LOCATOR,encode as directory
        from kernels.capture.image.initializers import prompt_chunk
        from models.flash.live import encode as live
        from tests.support.flash_image import captured_build,captured_initializer
        build=captured_build();data=build['data'];roles=data['live_roles']
        source_graph=build['graph']['source']
        source=json.loads(Path(data['manifest']).read_text())
        chunk=prompt_chunk(source['source_args'],source_graph)
        graph=dict(context=source_graph['context'],templates=[],chunk=chunk)
        self.assertEqual(prompt_chunk(source['source_args'],graph),chunk)
        self.assertEqual(prompt_chunk(['--prefill','128'],graph),128)
        arguments=(roles['roles'],roles['shape'],roles['max_t'],roles['plan'],
                   roles['residency'],roles['draft'],roles['slots'])
        captured=live(*arguments)
        self.assertEqual(live(*arguments,templates=source_graph['templates']),captured)
        from models.flash.tier import encode as expert_catalogue
        catalogue=json.loads(Path(data['source_catalog']).with_name('catalog.json').read_text())['objects']
        cold_experts=expert_catalogue({},data['prefill']['weights']['geometry'],catalogue,native=True)
        native=live(*arguments,templates=graph['templates'])
        self.assertEqual(struct.unpack_from('<I',native,8)[0],8)
        self.assertTrue(roles['draft']['appends'],'source metadata remains unchanged')
        with captured_initializer() as (original,base,size):
            original.seek(base+size-LOCATOR.size);locator=LOCATOR.unpack(original.read(LOCATOR.size))
            original.seek(base+locator[1]);root=ROOT.unpack(original.read(ROOT.size))
            payload_bytes=root[3]
            original.seek(base+locator[1]+root[20]);self.assertEqual(original.read(root[21]-root[20]),captured)
            original.seek(base+locator[1]+root[21]);experts=original.read(root[7]-root[21])
            prompt_at=(data['tokenizer']['offset']+data['tokenizer']['bytes']+7)&~7
            prompt=dict(offset=prompt_at,bytes=data['prefill']['bytes'])
            original.seek(base+prompt_at);prompt_header=original.read(96)
            weights_at,weights_size=struct.unpack_from('<QQ',prompt_header,80)
            original.seek(base+prompt_at+weights_at);architecture_weights=original.read(weights_size)
            # Anonymous sparse host input, never an Image/parts publication.
            # Only immutable Prompt/State/Catalogue/Live/Expert metadata is
            # read; no captured Program or model tensor payload is copied.
            # Zero holes emulate unused bytes, with no GPU/math claim.
            with os.fdopen(os.memfd_create('flash-model-admission',os.MFD_CLOEXEC),'w+b') as fixture:
                for part in (prompt,data['checkpoint'],data['catalog']):
                    original.seek(base+part['offset']);fixture.seek(part['offset'])
                    fixture.write(original.read(part['bytes']))
                original.seek(base+data['checkpoint']['offset']);checkpoint=original.read(data['checkpoint']['bytes'])
                checkpoint=checkpoint[:struct.unpack_from('<I',checkpoint,92)[0]]+bytes(16)
                state_source=dict(offset=(payload_bytes+7)&~7,bytes=len(checkpoint))
                fixture.seek(state_source['offset']);fixture.write(checkpoint);payload_bytes=state_source['offset']+len(checkpoint)
                def decode(live_bytes,state=None,expert_bytes=experts,controls=data['controls']['source']):
                    footer=directory(payload_bytes=payload_bytes,**data['description'],programs=None,
                        data=data['source'],controls=controls,graphs=graph,
                        state=state,text=dict(offset=data['tokenizer']['offset'],bytes=data['tokenizer']['bytes']),
                        prompt=prompt,catalog=data['catalog'],live=live_bytes,experts=expert_bytes,
                        architecture_weights=architecture_weights,architecture_chunk=struct.unpack_from('<I',prompt_header,72)[0])
                    fixture.seek(payload_bytes);fixture.write(footer);fixture.truncate();fixture.flush()
                    return subprocess.run([str(self.decoder),'--initializer',f'/proc/self/fd/{fixture.fileno()}'],
                        pass_fds=(fixture.fileno(),),capture_output=True,text=True)
                # Composition retains the original append metadata without replaying it.
                composed=decode(captured)
                self.assertEqual(composed.returncode,0,composed.stderr)
                self.assertEqual(json.loads(composed.stdout)['draft_appends'],len(roles['draft']['appends']))
                admitted=decode(native)
                self.assertEqual(admitted.returncode,0,admitted.stderr)
                out=json.loads(admitted.stdout)
                self.assertEqual((out['templates'],out['program_banks'],out['draft_appends']),(0,0,0))
                self.assertEqual((out['layers'],out['experts'],out['slots']),
                                 (roles['residency']['layers'],roles['residency']['experts'],roles['slots']['count']))
                self.assertEqual(out['prompt']['chunk'],chunk)
                self.assertIsNotNone(out['prompt']['draft'])
                self.assertGreater(out['factory_context_bytes'],0)
                self.assertTrue(out['driver_windows'])
                self.assertGreater(out['state_bytes'],0)
                self.assertGreater(out['state_device_bytes'],0)
                self.assertGreater(out['state_metadata_bytes'],0)
                # Native catalogue admission resolves source parts, without the old residency Tensor.
                cold=decode(native,expert_bytes=cold_experts)
                self.assertEqual(cold.returncode,0,cold.stderr)
                cold=json.loads(cold.stdout)
                self.assertEqual(cold['cache_slots'],0)
                self.assertEqual(cold['expert_source_parts'],data['prefill']['weights']['geometry']['layers']*6)
                from models.flash.live import native as declaration
                from models.flash.tier import HEADER as EH,FORMAT as EF
                g=data['prefill']['weights']['geometry'];h=EH.unpack_from(cold_experts)
                blob=max(EF.unpack_from(cold_experts,h[6]+layer*EF.size)[9] for layer in range(g['layers']))
                for extra,slots in (([],1),(['--batch','3'],3)):
                    raw=declaration(g,source['source_args']+extra,cache_blob=blob)
                    admitted=decode(raw,expert_bytes=cold_experts,controls=None)
                    self.assertEqual(admitted.returncode,0,admitted.stderr)
                    declared=json.loads(admitted.stdout)
                    self.assertEqual((declared['slots'],declared['templates'],declared['draft_appends'],declared['cache_slots']),
                        (slots,0,0,0))
                    self.assertEqual(declared['prompt']['chunk'],chunk)
                    self.assertEqual(declared['control_banks'],0)

                # The same consumer uses retained state declarations directly,
                # without allocating the fresh pools declared by composition.
                retained=decode(native,state_source)
                self.assertEqual(retained.returncode,0,retained.stderr)
                self.assertLess(json.loads(retained.stdout)['state_device_bytes'],out['state_device_bytes'])

    def test_captured_live_uses_one_format_with_and_without_draft_operands(self):
        from models.flash.live import encode as live
        from tests.support.flash_image import captured_build
        build=captured_build();roles=build['data']['live_roles']
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/'live.bin'
            for draft,templates in ((None,None),(roles['draft'],[]),(roles['draft'],None)):
                raw=live(roles['roles'],roles['shape'],roles['max_t'],roles['plan'],
                         roles['residency'],draft,roles['slots'],templates=templates)
                self.assertEqual(struct.unpack_from('<I',raw,8)[0],8)
                path.write_bytes(raw)
                out=json.loads(subprocess.check_output([str(self.decoder),'--live',str(path)],text=True))
                self.assertEqual(out['input'],draft is not None)
                self.assertEqual(out['rows'],roles['max_t'])
                self.assertEqual(out['slots'],roles['slots']['count'])

    def test_native_live_declaration_carries_capacities_without_addresses(self):
        from models.flash.live import native
        g=dict(heads=24,kv_heads=2,head_dim=256,rope_dims=64,idx_heads=4,idx_dim=128,
               idx_top_k=2048,layers=48,experts=512,top_k=10,hc=4,n=2560)
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/'live.bin'
            for context,spec,extra,rows,slots,drafts in (
                    (8192,6,[],8,1,5),
                    (16384,4,['--batch','3'],6,3,3),
                    (262144,2,['--suffix-draft','0','--lookup-chain','1'],3,1,1)):
                raw=native(g,['--max-context',str(context),'--spec',str(spec),'--mtp','/model/mtp/rt',
                    '--mtp-window','1024',*extra],cache_blob=1048576)
                path.write_bytes(raw)
                out=json.loads(subprocess.check_output([str(self.decoder),'--live',str(path)],text=True))
                self.assertEqual(out,dict(rows=rows,slots=slots,drafts=drafts,
                    context=context,window_cells=1024,input=True,port_addresses=0))
                for offset,value in ((8,6),(12,0),(24,0),(744,0x8000)):
                    bad=bytearray(raw);struct.pack_into('<I',bad,offset,value);path.write_bytes(bad)
                    result=subprocess.run([str(self.decoder),'--live',str(path)],capture_output=True,text=True)
                    self.assertNotEqual(result.returncode,0)

    def test_source_initializer_uses_original_pack_without_capture_inputs(self):
        from tools.paths import paths,build_locks
        from kernels.capture.image import initializers
        from models.flash import weights
        from models.flash.prompt import HEADER as PH
        catalogue=paths['build']/'capture/flash-8k/flash-prompt-modules.bin'
        if not catalogue.is_file():
            self.skipTest('Workspace Flash registered catalogue unavailable')
        selected=json.loads(Path('kernels/capture/image/flash-source.json').read_text())
        config=dict(selected['offload_data'],prefill_executable='registered-modules',
            prefill_state='/absent-captured-state',control_directory='/absent-captured-controls')
        graph=selected['offload_graphs']
        # Reuse only the registered module catalogue. This host fixture does
        # not compile CUDA, import opaque launches or copy captured tensors.
        with build_locks(paths['build']):
            registered=catalogue.read_bytes()
        with tempfile.TemporaryDirectory() as temporary:
            directory=Path(temporary)
            def modules(executable,output,*args,**kwargs):
                self.assertEqual(executable,'registered-modules')
                prompt=bytearray(registered);h=list(PH.unpack_from(prompt))
                binding=kwargs['weights'];delta=len(binding)-h[-1]
                prompt[h[-2]:h[-2]+h[-1]]=binding
                module_count,module_at=h[4],h[8]
                h[3]+=delta;h[13]+=delta;h[-1]=len(binding)
                PH.pack_into(prompt,0,*h)
                for i in range(module_count):
                    start,n=struct.unpack_from('<QQ',prompt,module_at+i*16)
                    struct.pack_into('<QQ',prompt,module_at+i*16,start+delta,n)
                path=output/'registered-prompt.bin';path.write_bytes(prompt)
                return path,[],dict(bytes=len(prompt))
            def capture(*args,**kwargs):raise AssertionError('Capture input was consulted')
            from kernels.capture.flash import prepare as cold_inputs
            recipe=directory/'source.json'
            recipe.write_text(json.dumps(dict(offload_data=config,offload_graphs=graph)))
            with patch.object(initializers,'prefill_modules',modules),\
                    patch.object(initializers,'prefill_state',capture),\
                    patch.object(initializers,'live_roles',capture),\
                    patch.object(initializers,'controls',capture),\
                    patch.object(weights,'Placement',capture):
                result=cold_inputs(recipe,directory/'cold')
            payload=Path(result['initializer']);produced=result['data']
            self.assertIsNone(result['programs'])
            self.assertIsNone(result['graph']['directory'])
            self.assertEqual(result['graph']['source'],graph)
            self.assertIsNone(produced['manifest'])
            self.assertIsNone(produced['controls'])
            self.assertIsNotNone(produced['checkpoint'])
            self.assertEqual(produced['model_raw_bytes'],0)
            source=produced['source']
            self.assertTrue(all(a['va']==0 for a in source['aliases']))
            gathered=[s for s in source['spans'] if s['kind']==1]
            self.assertEqual(len(gathered),1)
            self.assertEqual(gathered[0]['offset'],0)
            self.assertEqual(gathered[0]['source'],0)
            self.assertTrue(all(s['kind'] in (1,2) for s in source['spans']))
            self.assertGreater(produced['initialized_bytes'],payload.stat().st_size)
            decoded=json.loads(subprocess.check_output([str(self.decoder),'--initializer',str(payload)],text=True))
            self.assertEqual((decoded['templates'],decoded['program_banks'],decoded['control_banks']),(0,0,0))
            self.assertGreater(decoded['state_bytes'],0)
            self.assertEqual(decoded['prompt']['chunk'],graph['chunk'])
            self.assertEqual(decoded['prompt']['state']['ple_conv'],0)
            self.assertGreater(decoded['factory_context_bytes'],0)
            self.assertFalse(decoded['driver_windows'])
            # The real producer and Factory carry the selected full context
            # into target KV, draft KV and the original rotary table.
            arguments=config['arguments']
            context=int(arguments[arguments.index('--max-context')+1])
            self.assertEqual((decoded['context'],decoded['state_tokens'],
                              decoded['draft_context'],decoded['rotary_context']),
                             (context,context,context,context))
            self.assertEqual(decoded['kernel_bindings'],
                len(dict.fromkeys(name for name in decoded['prompt']['names'] if name is not None))+3)
            self.assertGreater(decoded['kernel_bindings'],512)

    def test_registered_only_image_has_no_opaque_code_payload_or_load(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);pack,code,init=inputs(root)
            context=dict.fromkeys(CONTEXT_FIELDS,0)
            context.update(local_window=0x200000000,shared_window=0x300000000,local_bytes=4096,valid_bytes=4096,pool_bytes=4096)
            prefix=b'original'+source_catalog(1<<20,0)
            # No capture payload path or recorded launches exist in this input.
            init.write_bytes(prefix+encode(payload_bytes=len(prefix),name='Flash',context=8192,vocab=100,
                programs=None,graphs=dict(context=context,templates=[]),data=tensors(0x100000),
                controls=None,catalog=dict(offset=8,bytes=len(prefix)-8)))
            from contextlib import redirect_stdout
            from io import StringIO
            from kernels.capture.cli import main
            output=StringIO()
            with redirect_stdout(output):
                self.assertEqual(main(['parts','--weights',str(pack),'--initializer',str(init),
                                       '--output',str(root/'parts')]),0)
            # The public command publishes the same original initializer,
            # without a recorded Program path or an empty placeholder file.
            parts=json.loads((root/'parts/flash-parts.json').read_text())
            raw=Path(parts['path']).read_bytes();h=HEADER.unpack_from(raw)
            self.assertEqual((h[5],h[6],h[7],h[8]),(512,0,512,init.stat().st_size))
            self.assertEqual((h[9],raw[512:]),(0,init.read_bytes()))
            out=subprocess.check_output([str(self.decoder),'--loads',parts['path']],text=True)
            self.assertEqual(json.loads(out),dict(templates=0,program_banks=0,program_bytes=0,loads=[0,1,0],local_window=context['local_window']))
            # Zero bytes has no intersection even with a marker inside init.
            changed=bytearray(raw);struct.pack_into('<Q',changed,32,1024)
            struct.pack_into('<I',changed,72,0);struct.pack_into('<I',changed,72,zlib.crc32(changed[:512]))
            Path(parts['path']).write_bytes(changed)
            self.assertEqual(subprocess.check_output([str(self.decoder),'--loads',parts['path']],text=True),out)
            # Registered entries may leave both driver windows to the owner.
            # The existing directory and load path carry no captured Context.
            init.write_bytes(prefix+encode(payload_bytes=len(prefix),name='Flash',context=8192,vocab=100,
                programs=None,graphs=dict(templates=[]),data=tensors(0x100000),
                controls=None,catalog=dict(offset=8,bytes=len(prefix)-8)))
            prepare(pack,None,init,root/'parts')
            leased=json.loads(subprocess.check_output([str(self.decoder),'--loads',parts['path']],text=True))
            self.assertEqual(leased,dict(templates=0,program_banks=0,program_bytes=0,loads=[0,1,0],local_window=0))
            # The same common decoder continues to admit the captured producer.
            pack,code,captured=inputs(root)
            old=prepare(pack,code,captured,root/'captured-parts')
            out=json.loads(subprocess.check_output([str(self.decoder),'--loads',old['path']],text=True))
            self.assertEqual((out['templates'],out['program_banks'],out['loads']),(1,1,[1,1,1]))
            with self.assertRaisesRegex(ValueError,'banks and templates'):
                encode(payload_bytes=len(prefix),name='Flash',context=8192,vocab=100,
                    programs=None,data=tensors(0x100000),controls=tensors(0x200000))

    def test_parts_keep_original_bytes_and_never_open_or_copy_the_weight_pack(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);pack,code,init=inputs(root,0)
            before=[p.read_bytes() for p in (pack,code,init)];original_open=Path.open
            def opened(path,*args,**kwargs):
                if path==pack:raise AssertionError('weight copy/read')
                return original_open(path,*args,**kwargs)
            with patch.object(Path,'open',opened):part=prepare(pack,code,init,root/'parts')
            raw=Path(part['path']).read_bytes();h=HEADER.unpack_from(raw)
            self.assertEqual(h[:3],(b'MOSFLC01',2,512));self.assertLess(len(raw),pack.stat().st_size)
            self.assertEqual((h[3],h[4]),(len(raw),1<<20))
            header=bytearray(raw[:512]);struct.pack_into('<I',header,72,0)
            self.assertEqual(h[-1],zlib.crc32(header))
            self.assertEqual(raw[h[5]:h[5]+h[6]],before[1]);self.assertEqual(raw[h[7]:h[7]+h[8]],before[2])
            self.assertEqual([p.read_bytes() for p in (pack,code,init)],before)
            self.assertEqual(struct.unpack_from('<Q',raw,h[7]+8+24)[0],1<<20)

    def test_old_derived_weight_copy_is_retired_before_small_parts_publish(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);pack,code,init=inputs(root);out=root/'parts';out.mkdir()
            legacy=out/'flash.raw';legacy.write_bytes(b'MOSFLC01'+bytes(4096))
            prepare(pack,code,init,out);self.assertFalse(legacy.exists());self.assertTrue(pack.exists())

    def test_boot_and_attachment_keep_weights_and_both_parts_at_their_own_devices(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);pack,code,init=inputs(root);manifest=root/'source.json'
            manifest.write_text(json.dumps(dict(source_pack=str(pack))))
            native=[]
            for n in range(2):
                path=root/f'native{n}.bin';path.write_bytes(bytes(512));native.append(dict(disk=dict(path=str(path),bytes=512,device='vd'+chr(97+n))))
            source=source_input(dict(manifest=str(manifest)),native,code,init,root/'parts');meta=source['parts_disk']
            config=attach_all(dict(data_disks=[dict(path=str(pack))]),[x['disk'] for x in native]+[source,meta],insert_scene_inputs=True)
            self.assertEqual([x['path'] for x in config['data_disks']],[x['disk']['path'] for x in native]+[str(pack),meta['path']])
            small=root/'small.bin';small.write_bytes(bytes(512));out=root/'boot';out.mkdir()
            segments=[(n,0,small) for n in (1,2,4,5)]+[(6,0,Path(x['disk']['path'])) for x in native]+[(7,0,code),(8,0,init)]
            parts={k:dict(meta,part=meta['parts'][str(k)]) for k in (7,8)}
            image=boot_disk(out,root/'images',segments,[],external_natives=[x['disk'] for x in native],source_disks={8:source},external_parts=parts)
            raw=image.read_bytes();self.assertEqual(struct.unpack_from('<I',raw,8)[0],4)
            for n,kind in ((6,7),(7,8)):
                row=struct.unpack_from('<IIQQQII',raw,24+n*40);part=meta['parts'][str(kind)]
                self.assertEqual(row,(kind,4,0,part['bytes'],part['offset']//512,part['crc32'],3 if kind==8 else 0))
            bad={k:dict(v) for k,v in parts.items()};bad[7]['source']=dict(source,path='foreign')
            with self.assertRaisesRegex(ValueError,'selected'):boot_disk(out,root/'images',segments,[],external_natives=[x['disk'] for x in native],source_disks={8:source},external_parts=bad)
