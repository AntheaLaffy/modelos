"""Flash packing and actual Rust directory admission, without device work."""
import ctypes as c
import json
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

from serve.image.flash_descriptor import encode as encode_directory, ROOT, BANK, ALIAS, LOCATOR, DATA_SOURCE, DATA_BANK, SPAN
from serve.image.strata_data import prepare
from serve.image.strata_programs import prepare as prepare_programs


def source_catalog(capacity=1000,physical=0,key=1):
    # One original logical file backed by one checked disk extent.
    header=struct.pack('<8sII3Q2I2Q64s',b'MOSCAT02',2,128,232,capacity,100,1,1,128,152,bytes(64))
    extent=struct.pack('<3Q',0,physical,100)
    obj=struct.pack('<16s6Q4I',bytes([key])+bytes(15),0,100,100,0,0,0,0xffffffff,2,1,0)
    return header+extent+obj

def programs():
    return dict(bytes=4096,banks=[dict(source=0,bytes=4096,first=0,count=1)],
                aliases=[dict(bank=0,va=0x6000000000)])


def tensors(va, source=0):
    return dict(pack_bytes=100,initialized_bytes=1,
        banks=[dict(bytes=4096,first=0,count=1,alias=0,aliases=1,tier=0)],
        spans=[dict(offset=0,bytes=1,source=source,kind=1)],
        aliases=[dict(bank=0,va=va)])


def graph_source(directory):
    """Zeroed host-only backing, never submitted as device instructions."""
    path = Path(directory)/'graph-input.bin'
    path.write_bytes(struct.pack('<Q',0x1000)+bytes(384)+bytes(20))
    from serve.image.flash_descriptor import CONTEXT_FIELDS
    context = dict.fromkeys(CONTEXT_FIELDS,0)
    context.update(local_window=0x200000000,shared_window=0x300000000,
                   local_bytes=4096,valid_bytes=4096,pool_bytes=4096)
    return dict(payload=str(path),payload_bytes=path.stat().st_size,context=context,
        templates=[dict(kind=0,rows=1,qmd_offset=0,qmds=1,
            counters=[(0x9000,0,16,0)],fences=[(0,1,4,0)],fence_of=[0],waits=[],ranks=[0],
            publications=[dict(push=[dict(source_offset=392,bytes=20)],
                               completion=dict(va=0x9000,expected=1))])])


def encode(**fields):
    with tempfile.TemporaryDirectory() as directory:
        fields.setdefault('graphs',graph_source(directory))
        return encode_directory(**fields)


class GraphAbi(c.Structure):
    _fields_=[('submissions',c.c_uint32),('fences',c.c_uint32),('counters',c.c_uint32),('waits',c.c_uint32)]
class GraphWorkspace(c.Structure):
    _fields_=[(key,c.c_uint64) for key in ('tables','submissions','fences','counters','waits','selected','end')]


class TextSource(c.Structure):
    _fields_=[('offset',c.c_uint64),('bytes',c.c_uint64)]


class Description(c.Structure):
    _fields_ = [('name', c.c_void_p), ('context', c.c_uint64), ('vocab', c.c_uint32), ('key', c.c_uint64)]
class ProgramBank(c.Structure):
    _fields_ = [('source',c.c_uint64),('bytes',c.c_uint64),('first',c.c_uint32),('count',c.c_uint32)]
class Alias(c.Structure):
    _fields_ = [('bank',c.c_uint32),('reserved',c.c_uint32),('va',c.c_uint64)]
class Source(c.Structure):
    _fields_ = [('bytes',c.c_uint64),('banks',c.POINTER(ProgramBank)),('aliases',c.POINTER(Alias)),
                ('count',c.c_uint32),('maps',c.c_uint32)]
class DataBank(c.Structure):
    _fields_=[('bytes',c.c_uint64),('first',c.c_uint32),('count',c.c_uint32),
              ('alias',c.c_uint32),('aliases',c.c_uint32),('tier',c.c_uint32),('reserved',c.c_uint32)]
class DataSpan(c.Structure):
    _fields_=[('offset',c.c_uint64),('bytes',c.c_uint64),('source',c.c_uint64),('kind',c.c_uint32),('reserved',c.c_uint32)]
class DataSource(c.Structure):
    _fields_=[('banks',c.POINTER(DataBank)),('spans',c.POINTER(DataSpan)),('aliases',c.POINTER(Alias)),
              ('raw_bytes',c.c_uint64),('pack_bytes',c.c_uint64),('initialized_bytes',c.c_uint64),
              ('count',c.c_uint32),('parts',c.c_uint32),('maps',c.c_uint32)]
class Binding(c.Structure):
    _fields_ = [('source',Source),('controls',DataSource),('owner_bytes',c.c_uint64),
                ('banks_offset',c.c_uint64),('maps_offset',c.c_uint64),
                ('control_banks_offset',c.c_uint64),('control_maps_offset',c.c_uint64),('graphs',GraphWorkspace)]


class GraphQmd(c.Structure):
    _fields_=[('source',c.c_uint64),('words',c.c_uint32*96)]
class GraphPush(c.Structure):
    _fields_=[('data',c.c_void_p),('tail',c.c_uint64),('bytes',c.c_uint32),('value',c.c_uint32)]
class GraphFrame(c.Structure):
    _fields_=[('qmds',c.POINTER(GraphQmd)),('pushes',c.POINTER(GraphPush)),('qmd_count',c.c_uint32),('count',c.c_uint32)]
class GraphWait(c.Structure):
    _fields_=[('producer',c.c_uint32),('consumer',c.c_uint32),('publication',c.c_uint32),('mode',c.c_uint32),
              ('flag',c.c_uint64),('value',c.c_uint32),('reserved',c.c_uint32)]
class GraphTemplate(c.Structure):
    _fields_=[('kind',c.c_uint32),('rows',c.c_uint32),('counters',c.c_uint32),
              ('source',c.POINTER(GraphFrame)),('counter',c.c_void_p),('fence',c.c_void_p),
              ('fence_of',c.POINTER(c.c_uint32)),('waits',c.POINTER(GraphWait)),('wait_count',c.c_uint32),
              ('ranks',c.POINTER(c.c_uint32))]
class GraphView(c.Structure):
    _fields_=[('context',c.c_void_p),('templates',c.POINTER(GraphTemplate)),
              ('count',c.c_uint32),('max_publications',c.c_uint32),
              ('max_counters',c.c_uint32),('max_waits',c.c_uint32)]


class FlashDescriptor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        subprocess.run(['rustc', '--edition=2021', '--crate-type=cdylib',
                        'os/image/tests/image_host.rs', '-Cpanic=abort',
                        '-Copt-level=1', '-o', str(cls.root/'image.so')], check=True)
        cls.native = c.CDLL(str(cls.root/'image.so'))
        cls.native.mos_image_directory_describe.argtypes = [c.c_void_p,c.c_uint64,c.c_uint64,c.c_uint32,c.POINTER(Description)]
        cls.native.mos_image_directory_describe.restype = c.c_int
        cls.native.mos_image_directory_text.argtypes=[c.c_void_p,c.c_uint64,c.POINTER(TextSource)]
        cls.native.mos_image_directory_text.restype=c.c_int
        cls.native.mos_image_directory_state.argtypes=[c.c_void_p,c.c_uint64,c.POINTER(TextSource)]
        cls.native.mos_image_directory_state.restype=c.c_int
        cls.native.mos_image_directory_prompt.argtypes=[c.c_void_p,c.c_uint64,c.POINTER(TextSource)]
        cls.native.mos_image_directory_prompt.restype=c.c_int
        cls.native.mos_image_directory_catalog.argtypes=[c.c_void_p,c.c_uint64,c.POINTER(TextSource)]
        cls.native.mos_image_directory_catalog.restype=c.c_int
        cls.native.mos_image_directory_live.argtypes=[c.c_void_p,c.c_uint64,c.POINTER(TextSource)]
        cls.native.mos_image_directory_live.restype=c.c_int
        shim=cls.root/'source.c'
        shim.write_text('#include <string.h>\n#include "serve/offload/catalog.c"\n')
        subprocess.run(['cc','-shared','-fPIC','-Werror','-I','.',str(shim),'-o',str(cls.root/'catalog.so')],check=True)
        cls.catalog=c.CDLL(str(cls.root/'catalog.so'))
        cls.catalog.mos_source_catalog_validate.argtypes=[c.c_void_p,c.c_uint64,c.POINTER(c.c_void_p)]
        cls.catalog.mos_source_object_find.argtypes=[c.c_void_p,c.c_void_p]
        cls.catalog.mos_source_object_find.restype=c.c_void_p
        cls.native.mos_image_owner_layout.argtypes = [c.c_void_p,c.c_uint64,c.c_uint64,c.c_uint32,c.c_uint32,c.POINTER(GraphAbi),c.POINTER(Binding)]
        cls.native.mos_image_owner_layout.restype = c.c_int

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_catalogue_key_is_independent_of_program_format(self):
        for key in (1,2,77):
            rc,out,_=self.decode(self.suffix(key=key))
            self.assertEqual(rc,0)
            self.assertEqual(out.key,key)
        payload=bytearray(self.suffix());at=LOCATOR.unpack_from(payload,len(payload)-LOCATOR.size)[1]
        struct.pack_into('<Q',payload,at+24,0)
        self.assertLess(self.decode(bytes(payload))[0],0)

    def test_tokenizer_extent_is_bound_from_the_same_immutable_image(self):
        for text in [None,dict(offset=2,bytes=5)]:
            payload=self.suffix(text=text)
            raw=c.create_string_buffer(payload);out=TextSource(91,92)
            self.assertEqual(self.native.mos_image_directory_text(raw,len(payload),c.byref(out)),0)
            self.assertEqual((out.offset,out.bytes),(0,0) if text is None else (2,5))
            if text:
                broken=bytearray(payload)
                directory=LOCATOR.unpack_from(broken,len(broken)-LOCATOR.size)[1]
                text_at=struct.unpack_from('<I',broken,directory+88)[0]
                struct.pack_into('<Q',broken,directory+text_at+8,100)
                bad=c.create_string_buffer(bytes(broken));out=TextSource(91,92)
                self.assertEqual(self.native.mos_image_directory_text(bad,len(broken),c.byref(out)),-22)
                self.assertEqual((out.offset,out.bytes),(91,92))
        with self.assertRaises(ValueError):
            self.suffix(text=dict(offset=7,bytes=2))

    def test_checkpoint_extent_is_owned_by_the_same_image(self):
        for state in [None,dict(offset=0,bytes=8)]:
            payload=self.suffix(state=state,text=dict(offset=2,bytes=5))
            raw=c.create_string_buffer(payload);out=TextSource(91,92)
            self.assertEqual(self.native.mos_image_directory_state(raw,len(payload),c.byref(out)),0)
            self.assertEqual((out.offset,out.bytes),(0,0) if state is None else (0,8))
            if state:
                directory=LOCATOR.unpack_from(payload,len(payload)-LOCATOR.size)[1]
                state_at=struct.unpack_from('<I',payload,directory+84)[0]
                for field,value in [(0,1),(8,9),(8,0)]:
                    broken=bytearray(payload);struct.pack_into('<Q',broken,directory+state_at+field,value)
                    bad=c.create_string_buffer(bytes(broken));out=TextSource(91,92)
                    self.assertEqual(self.native.mos_image_directory_state(bad,len(broken),c.byref(out)),-22)
                    self.assertEqual((out.offset,out.bytes),(91,92))
        for state in [dict(offset=1,bytes=1),dict(offset=0,bytes=9)]:
            with self.assertRaises(ValueError):self.suffix(state=state)

    def test_prompt_catalogue_extent_is_bound_to_the_selected_image(self):
        for prompt in [None,dict(offset=0,bytes=8)]:
            payload=self.suffix(prompt=prompt,state=dict(offset=0,bytes=8),text=dict(offset=2,bytes=5))
            raw=c.create_string_buffer(payload);out=TextSource(91,92)
            self.assertEqual(self.native.mos_image_directory_prompt(raw,len(payload),c.byref(out)),0)
            self.assertEqual((out.offset,out.bytes),(0,0) if prompt is None else (0,8))
            if prompt:
                directory=LOCATOR.unpack_from(payload,len(payload)-LOCATOR.size)[1]
                at=struct.unpack_from('<I',payload,directory+92)[0]
                for field,value in [(0,1),(8,9),(8,0)]:
                    broken=bytearray(payload);struct.pack_into('<Q',broken,directory+at+field,value)
                    bad=c.create_string_buffer(bytes(broken));out=TextSource(91,92)
                    self.assertEqual(self.native.mos_image_directory_prompt(bad,len(broken),c.byref(out)),-22)
                    self.assertEqual((out.offset,out.bytes),(91,92))
        for prompt in [dict(offset=1,bytes=1),dict(offset=0,bytes=9)]:
            with self.assertRaises(ValueError):self.suffix(prompt=prompt)

    def decode(self, payload, capacity=16384, vocab=151936):
        raw = c.create_string_buffer(payload)
        out = Description(None,123,456)
        rc = self.native.mos_image_directory_describe(raw,len(payload),capacity,vocab,c.byref(out))
        return rc,out,raw

    def bind(self,payload,prefix=123,bank_stride=24,map_stride=16):
        raw = c.create_string_buffer(payload)
        out = Binding();out.owner_bytes=999
        abi=GraphAbi(48,24,24,24)
        rc = self.native.mos_image_owner_layout(raw,len(payload),prefix,bank_stride,map_stride,c.byref(abi),c.byref(out))
        return rc,out,raw

    def suffix(self,**fields):
        values=dict(payload_bytes=8,name='Flash',context=8192,vocab=151936,programs=programs(),
                    data=tensors(0x7000000000),controls=tensors(0x7100000000,1))
        values.update(fields)
        return b'original'+encode(**values)

    def test_actual_producers_publish_identity_and_original_program_tables(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            program_dir=root/'programs';program_dir.mkdir()
            (program_dir/'programs.bin').write_bytes(b'P'*8192)
            objects=[dict(kind='program',allocation=i+1,source_offset=i*4096,bytes=4096,
                aliases=[dict(va=0x6000000000+i*4096,offset=0,bytes=4096)]) for i in range(2)]
            (program_dir/'image.json').write_text(json.dumps(dict(format='modelos-strata-program-objects-v1',
                payload='programs.bin',payload_bytes=8192,objects=objects,producer_commit='retained-producer',
                entries=[dict(allocation=1,offset=128,va=0x6000000080)],boundary='original Program objects')))
            original, program_report=prepare_programs(dict(directory=str(program_dir)))
            (root/'raw.bin').write_bytes(b'R'*128)
            (root/'pack.bin').write_bytes(b'P'*1000)
            (root/'catalog.bin').write_bytes(source_catalog())
            run=root/'run';run.mkdir()
            (run/'config.json').write_text(json.dumps(dict(args=['--max-context','16384'])))
            tokenizer=root/'tokenizer';tokenizer.mkdir()
            (tokenizer/'tokenizer.json').write_bytes(b'vocabulary-bytes')
            (tokenizer/'image.json').write_text(json.dumps(dict(tokenizer='tokenizer.json',
                model='Flash-runtime-model',vocab=151936)))
            manifest=dict(format='modelos-strata-initial-sources-v1',model='Flash-runtime-model',
                producer_commit='retained-producer',source_run=str(run),source_pack=str(root/'pack.bin'),
                source_catalog=str(root/'catalog.bin'),source_logical_bytes=100,raw='raw.bin',raw_bytes=128,
                bytes=4096,excluded_expert_allocations=[],
                banks=[dict(allocation=1,backing_bytes=4096,host_bank=None,initial_spans=[[0,4096]],
                aliases=[dict(va=0x700000000000,offset=0,bytes=4096)])],
                spans=[dict(allocation=1,offset=0,bytes=128,kind='raw',source=0),
                       dict(allocation=1,offset=128,bytes=3968,kind='zero',source=0)])
            (root/'model.json').write_text(json.dumps(manifest))
            controls=root/'controls';controls.mkdir()
            (controls/'controls.bin').write_bytes(b'C'*4096)
            (controls/'image.json').write_text(json.dumps(dict(
                format='modelos-strata-driver-control-objects-v1',model=manifest['model'],
                producer_commit='retained-producer',source_run=str(run),source_pack=manifest['source_pack'],
                payload='controls.bin',payload_bytes=4096,boundary='original controls',
                objects=[dict(allocation=2,kind='driver-control',tier=0,bytes=4096,
                    aliases=[dict(va=0x710000000000,offset=0,bytes=4096)])],
                templates=[dict(name='decode',versions=[dict(allocation=2,source_offset=0,bytes=4096)],
                    constant_buffers=[])])))
            payload,report=prepare(dict(manifest=str(root/'model.json'),
                tokenizer_directory=str(tokenizer),control_directory=str(controls)),root/'data.h',programs=program_report['source'],graphs=graph_source(root))
            raw=payload.read_bytes()
            self.assertEqual(raw[:4240],b'R'*128+b'C'*4096+b'vocabulary-bytes')
            rc,description,backing=self.decode(raw)
            self.assertEqual(rc,0)
            self.assertEqual(c.string_at(description.name),b'Flash-runtime-model')
            self.assertEqual((description.context,description.vocab),(16384,151936))
            self.assertTrue(c.addressof(backing)<=description.name<c.addressof(backing)+len(raw))
            self.assertEqual(report['raw_bytes'],len(raw))
            self.assertEqual((root/'raw.bin').read_bytes(),b'R'*128)
            self.assertEqual(original.read_bytes(),b'P'*8192)
            rc,binding,hold=self.bind(raw)
            self.assertEqual(rc,0)
            self.assertEqual((binding.source.bytes,binding.source.count,binding.source.maps),(8192,2,2))
            self.assertEqual((binding.banks_offset,binding.maps_offset),(128,176))
            self.assertEqual(binding.owner_bytes,binding.graphs.end)
            self.assertGreater(binding.graphs.tables,binding.control_maps_offset)
            self.assertEqual((binding.control_banks_offset,binding.control_maps_offset),(208,232))
            self.assertEqual((binding.controls.count,binding.controls.maps,binding.controls.raw_bytes),(1,1,len(raw)))
            self.assertEqual(binding.controls.spans[0].source,128)
            self.assertEqual(binding.source.banks[1].source,4096)
            self.assertEqual(binding.source.aliases[1].va,0x6000001000)
            self.assertTrue(c.addressof(hold)<=c.addressof(binding.source.banks.contents)<c.addressof(hold)+len(raw))

    def test_live_part_borrows_selected_image_and_rejects_bad_directory_offsets(self):
        from models.flash.test_live import source
        held=[]
        for tokens in (2,9):
            part=source(tokens); payload=self.suffix(live=part)
            raw=c.create_string_buffer(payload); out=TextSource(91,92)
            self.assertEqual(self.native.mos_image_directory_live(raw,len(payload),c.byref(out)),0)
            self.assertEqual(c.string_at(c.addressof(raw)+out.offset,out.bytes),part)
            held.append((raw,out,part))
        raw,out,part=held[0]
        self.assertEqual(c.string_at(c.addressof(raw)+out.offset,out.bytes),part)
        original=self.suffix(live=source())
        at=LOCATOR.unpack_from(original,len(original)-LOCATOR.size)[1]
        for live_at in (1,104,0xffffffff):
            broken=bytearray(original);struct.pack_into('<I',broken,at+100,live_at)
            raw=c.create_string_buffer(bytes(broken));out=TextSource(91,92)
            self.assertLess(self.native.mos_image_directory_live(raw,len(broken),c.byref(out)),0)
            self.assertEqual((out.offset,out.bytes),(91,92))

    def test_foreign_or_incomplete_directory_preserves_output(self):
        payload=self.suffix()
        at=LOCATOR.unpack(payload[-LOCATOR.size:])[1]
        for offset in (0,8,12,16,44,72,95):
            changed=bytearray(payload);changed[at+offset]^=0x80
            rc,out,_=self.decode(bytes(changed))
            self.assertLess(rc,0)
            self.assertEqual((out.name,out.context,out.vocab),(None,123,456))
        for version in (5,6,7,8,9):
            changed=bytearray(payload);struct.pack_into('<I',changed,at+8,version)
            rc,out,_=self.decode(bytes(changed));self.assertEqual(rc,-22)
        rc,out,_=self.decode(payload[:-1])
        self.assertLess(rc,0);self.assertEqual(out.context,123)

    def test_program_extent_alias_and_workspace_failures_publish_nothing(self):
        payload=self.suffix()
        at=LOCATOR.unpack(payload[-LOCATOR.size:])[1]
        for offset in (ROOT.size,ROOT.size+8,ROOT.size+16,ROOT.size+20,ROOT.size+BANK.size,ROOT.size+BANK.size+8):
            changed=bytearray(payload);changed[at+offset]^=1
            rc,out,_=self.bind(bytes(changed))
            self.assertLess(rc,0);self.assertEqual(out.owner_bytes,999)
        for prefix,bank_stride,map_stride in [(2**64-1,24,16),(123,3,16)]:
            rc,out,_=self.bind(payload,prefix,bank_stride,map_stride)
            self.assertLess(rc,0);self.assertEqual(out.owner_bytes,999)

    def test_tensor_and_control_sources_are_checked_before_owner_publication(self):
        payload=self.suffix()
        base=LOCATOR.unpack(payload[-LOCATOR.size:])[1]
        root=ROOT.unpack_from(payload,base)
        data,control=root[13:15]
        for offset in (0,16,24,28,32,36,40,44,DATA_SOURCE.size,DATA_SOURCE.size+28):
            changed=bytearray(payload);changed[base+data+offset]^=1
            rc,out,_=self.bind(bytes(changed))
            self.assertLess(rc,0);self.assertEqual(out.owner_bytes,999)
        fields=DATA_SOURCE.unpack_from(payload,base+data)
        span_at=fields[7]
        for offset,value in [(span_at+16,8),(span_at+24,3),(span_at+28,1)]:
            changed=bytearray(payload)
            struct.pack_into('<Q' if offset==span_at+16 else '<I',changed,base+offset,value)
            rc,out,_=self.bind(bytes(changed))
            self.assertLess(rc,0);self.assertEqual(out.owner_bytes,999)
        alias_at=DATA_SOURCE.unpack_from(payload,base+control)[8]
        changed=bytearray(payload)
        struct.pack_into('<Q',changed,base+alias_at+8,0x7000000000)
        rc,out,_=self.bind(bytes(changed))
        self.assertLess(rc,0);self.assertEqual(out.owner_bytes,999)

    def test_admission_uses_actual_program_context_and_embedding_capacity(self):
        payload=self.suffix(context=16384)
        for context,vocab in [(8192,151936),(16384,248320)]:
            rc,out,_=self.decode(payload,context,vocab)
            self.assertEqual(rc,-95)
            self.assertEqual((out.name,out.context,out.vocab),(None,123,456))

    def test_retained_original_program_manifest_uses_the_same_runtime_directory(self):
        root=Path('/workspaces/core/mtp-family/family/programs')
        if not (root/'image.json').exists():
            self.skipTest('retained original Program witness unavailable')
        _,report=prepare_programs(dict(directory=str(root)))
        raw=self.suffix(programs=report['source'],name='Flash-'+('x'*8192))
        rc,binding,hold=self.bind(raw)
        self.assertEqual(rc,0)
        self.assertEqual((binding.source.count,binding.source.maps,binding.source.bytes),
                         (report['objects'],report['aliases'],report['bytes']))
        for i,row in enumerate(report['source']['banks']):
            self.assertEqual((binding.source.banks[i].source,binding.source.banks[i].bytes),
                             (row['source'],row['bytes']))

    def test_retained_graph_bytes_and_all_wait_patchpoints_bind_from_image(self):
        from serve.image.strata_graphs import prepare as prepare_graphs
        from serve.image.flash_descriptor import CONTEXT_FIELDS,GRAPH_CONTEXT
        repo=Path(__file__).resolve().parents[2]
        inputs=json.loads((repo/'serve/image/inputs.json').read_text())
        with tempfile.TemporaryDirectory() as directory:
            report=prepare_graphs(inputs['offload_graphs'],Path(directory)/'ports.h',
                                  programs=inputs['offload_programs'])
            source=report['source']
            # The actual control initializer remains the source of immutable
            # operands even though activation Moves every control bank to VRAM.
            from serve.image.strata_data import controls as prepare_controls
            empty=Path(directory)/'empty.bin';empty.write_bytes(b'')
            payload,_,controls=prepare_controls(inputs['offload_data']['control_directory'],
                dict(raw_bytes=0,source_logical_bytes=100),empty,Path(directory)/'controls.h',[])
            initial=payload.read_bytes()
            raw=initial+encode_directory(payload_bytes=len(initial),name='Flash',context=8192,vocab=151936,
                programs=programs(),data=tensors(0x7000000000),controls=controls['source'],
                graphs=source,initialization=payload)
            rc,owner,backing=self.bind(raw)
            self.assertEqual(rc,0)
            workspace=c.create_string_buffer(owner.graphs.submissions-owner.graphs.tables)
            view=GraphView()
            self.native.mos_image_graph_bind.argtypes=[c.c_void_p,c.c_uint64,c.c_void_p,c.c_uint64,c.POINTER(GraphView)]
            rc=self.native.mos_image_graph_bind(backing,len(raw),workspace,c.sizeof(workspace),c.byref(view))
            self.assertEqual(rc,0)
            self.assertEqual(view.count,len(source['templates']))
            self.assertEqual(c.string_at(view.context,72),GRAPH_CONTEXT.pack(*(source['context'][k] for k in CONTEXT_FIELDS)))
            cuts=0
            with Path(source['payload']).open('rb') as original:
                for index,wanted in enumerate(source['templates']):
                    actual=view.templates[index];frame=actual.source.contents
                    self.assertEqual((actual.kind,actual.rows,frame.qmd_count,frame.count),
                                     (wanted['kind'],wanted['rows'],wanted['qmds'],len(wanted['publications'])))
                    original.seek(wanted['qmd_offset'])
                    self.assertEqual(c.string_at(frame.qmds,frame.qmd_count*392),
                                     original.read(frame.qmd_count*392))
                    self.assertEqual(list(actual.ranks[:frame.qmd_count]),wanted['ranks'])
                    self.assertEqual(actual.wait_count,len(wanted['waits']));cuts+=actual.wait_count
                    for n,(producer,consumer,publication,parameters,mode) in enumerate(wanted['waits']):
                        alias=next(a for a in controls['source']['aliases']
                                   if a['va']<=parameters< a['va']+controls['source']['banks'][a['bank']]['bytes'])
                        bank=controls['source']['banks'][alias['bank']]
                        span=controls['source']['spans'][bank['first']]
                        flag,value=struct.unpack_from('<QI',initial,span['source']+parameters-alias['va'])
                        wait=actual.waits[n]
                        self.assertEqual((wait.producer,wait.consumer,wait.publication,wait.mode,wait.flag,wait.value,wait.reserved),
                                         (producer,consumer,publication,mode,flag,value,0))
                    for n,p in enumerate(wanted['publications']):
                        expected=b''
                        for part in p['push']:
                            original.seek(part['source_offset']);expected+=original.read(part['bytes'])
                        push=frame.pushes[n]
                        self.assertEqual(c.string_at(push.data,push.bytes),expected)
                        self.assertEqual((push.tail,push.value),(p['completion']['va'],p['completion']['expected']))
            self.assertEqual(cuts,sum(t['device_waits'] for t in report['templates']))
            self.assertGreater(cuts,0)

    def test_graph_ranges_and_reification_failures_leave_views_unpublished(self):
        payload=self.suffix()
        base=LOCATOR.unpack(payload[-LOCATOR.size:])[1]
        graph_at=ROOT.unpack_from(payload,base)[15]
        _,templates,context,_=struct.unpack_from('<4I',payload,base+graph_at)
        template=struct.unpack_from('<16I',payload,base+templates)
        for offset,value in [(graph_at,0),(templates+8,0),(template[4],1),
                             (template[6],0),(template[8]+8,1),(template[10],1)]:
            changed=bytearray(payload);struct.pack_into('<I',changed,base+offset,value)
            rc,out,_=self.bind(bytes(changed))
            self.assertLess(rc,0);self.assertEqual(out.owner_bytes,999)
        rc,owner,backing=self.bind(payload);self.assertEqual(rc,0)
        workspace=c.create_string_buffer(owner.graphs.submissions-owner.graphs.tables)
        view=GraphView();view.count=999
        self.native.mos_image_graph_bind.argtypes=[c.c_void_p,c.c_uint64,c.c_void_p,c.c_uint64,c.POINTER(GraphView)]
        for storage,size in [(workspace,c.sizeof(workspace)-1),(backing,c.sizeof(workspace))]:
            rc=self.native.mos_image_graph_bind(backing,len(payload),storage,size,c.byref(view))
            self.assertLess(rc,0);self.assertEqual(view.count,999)

    def test_invalid_identity_is_rejected_at_publication(self):
        for fields in [dict(name=''),dict(name='bad\0name'),dict(context=0),dict(vocab=0),dict(key=0)]:
            with self.assertRaises(ValueError):
                self.suffix(**fields)


    def test_expert_part_is_distinct_from_live_and_directory_bounds_are_checked(self):
        from models.flash.test_live import source
        from models.flash.test_tier import fixture
        self.native.mos_image_directory_experts.argtypes=[c.c_void_p,c.c_uint64,c.POINTER(TextSource)]
        live,experts=source(),fixture()
        payload=self.suffix(live=live,experts=experts);raw=c.create_string_buffer(payload)
        first,second=TextSource(),TextSource()
        self.assertEqual(self.native.mos_image_directory_live(raw,len(payload),c.byref(first)),0)
        self.assertEqual(self.native.mos_image_directory_experts(raw,len(payload),c.byref(second)),0)
        self.assertEqual(first.offset+first.bytes,second.offset)
        self.assertEqual(c.string_at(c.addressof(raw)+first.offset,first.bytes),live)
        self.assertEqual(c.string_at(c.addressof(raw)+second.offset,second.bytes),experts)
        _,root,_,_,_=LOCATOR.unpack_from(payload,len(payload)-LOCATOR.size)
        for at,value in ((104,1),(104,first.offset-8-root),(104,0xffffffff),(108,1)):
            data=bytearray(payload);struct.pack_into('<I',data,root+at,value)
            storage=c.create_string_buffer(bytes(data));out=TextSource(91,92)
            self.assertLess(self.native.mos_image_directory_experts(storage,len(data),c.byref(out)),0)
            self.assertEqual((out.offset,out.bytes),(91,92))

    def test_source_catalogue_is_borrowed_from_each_selected_image(self):
        self.assertEqual(ROOT.size,112)
        holders=[]
        for physical,key in ((0,1),(256,2)):
            catalog=source_catalog(1000,physical,key)
            prefix=b'original'+catalog
            payload=self.suffix(payload_bytes=len(prefix),catalog=dict(offset=8,bytes=len(catalog)))[8:]
            raw=c.create_string_buffer(prefix+payload)
            extent=TextSource(91,92)
            self.assertEqual(self.native.mos_image_directory_catalog(raw,len(prefix+payload),c.byref(extent)),0)
            self.assertEqual((extent.offset,extent.bytes),(8,232))
            view=c.c_void_p()
            self.assertEqual(self.catalog.mos_source_catalog_validate(c.addressof(raw)+extent.offset,extent.bytes,c.byref(view)),0)
            self.assertEqual(view.value,c.addressof(raw)+8)
            self.assertEqual(c.string_at(view,extent.bytes),catalog)
            holds=(raw,view,key,physical)
            holders.append(holds)
        # The later selection cannot redirect a retained earlier borrower.
        for raw,view,key,physical in holders:
            object_key=c.create_string_buffer(bytes([key])+bytes(15))
            found=self.catalog.mos_source_object_find(view,object_key)
            self.assertEqual(found,view.value+152)
            self.assertEqual(struct.unpack('<Q',c.string_at(view.value+136,8))[0],physical)
            missing=c.create_string_buffer(bytes([3-key])+bytes(15))
            self.assertIsNone(self.catalog.mos_source_object_find(view,missing))
        payload=self.suffix(catalog=dict(offset=0,bytes=8))
        directory=LOCATOR.unpack_from(payload,len(payload)-LOCATOR.size)[1]
        at=struct.unpack_from('<I',payload,directory+96)[0]
        for position,value in ((directory+100,1),(directory+at,1),(directory+at+8,9),(directory+at+8,0)):
            broken=bytearray(payload);struct.pack_into('<Q' if position!=directory+100 else '<I',broken,position,value)
            raw=c.create_string_buffer(bytes(broken));extent=TextSource(91,92)
            self.assertEqual(self.native.mos_image_directory_catalog(raw,len(broken),c.byref(extent)),-22)
            self.assertEqual((extent.offset,extent.bytes),(91,92))
        for catalog in (dict(offset=1,bytes=1),dict(offset=0,bytes=9)):
            with self.assertRaises(ValueError):self.suffix(catalog=catalog)


if __name__ == '__main__':
    unittest.main()
