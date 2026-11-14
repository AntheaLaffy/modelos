"""Flash packing and actual Rust directory admission, without device work."""
import ctypes as c
import json
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

from serve.image.flash_descriptor import encode, ROOT, BANK, ALIAS, LOCATOR, DATA_SOURCE, DATA_BANK, SPAN
from serve.image.strata_data import prepare
from serve.image.strata_programs import prepare as prepare_programs


def programs():
    return dict(bytes=4096,banks=[dict(source=0,bytes=4096,first=0,count=1)],
                aliases=[dict(bank=0,va=0x6000000000)])


def tensors(va, source=0):
    return dict(pack_bytes=100,initialized_bytes=1,
        banks=[dict(bytes=4096,first=0,count=1,alias=0,aliases=1,tier=0)],
        spans=[dict(offset=0,bytes=1,source=source,kind=1)],
        aliases=[dict(bank=0,va=va)])


class Description(c.Structure):
    _fields_ = [('name', c.c_void_p), ('context', c.c_uint64), ('vocab', c.c_uint32)]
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
                ('control_banks_offset',c.c_uint64),('control_maps_offset',c.c_uint64)]


class FlashDescriptor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        subprocess.run(['rustc', '--edition=2021', '--crate-type=cdylib',
                        'serve/core/tests/support/image_host.rs', '-Cpanic=abort',
                        '-Copt-level=1', '-o', str(cls.root/'image.so')], check=True)
        cls.native = c.CDLL(str(cls.root/'image.so'))
        cls.native.mos_flash_image_describe.argtypes = [c.c_void_p,c.c_uint64,c.c_uint64,c.c_uint32,c.POINTER(Description)]
        cls.native.mos_flash_image_describe.restype = c.c_int
        cls.native.mos_flash_image_bind_owner.argtypes = [c.c_void_p,c.c_uint64,c.c_uint64,c.c_uint32,c.c_uint32,c.POINTER(Binding)]
        cls.native.mos_flash_image_bind_owner.restype = c.c_int

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def decode(self, payload, capacity=16384, vocab=151936):
        raw = c.create_string_buffer(payload)
        out = Description(None,123,456)
        rc = self.native.mos_flash_image_describe(raw,len(payload),capacity,vocab,c.byref(out))
        return rc,out,raw

    def bind(self,payload,prefix=123,bank_stride=24,map_stride=16):
        raw = c.create_string_buffer(payload)
        out = Binding();out.owner_bytes=999
        rc = self.native.mos_flash_image_bind_owner(raw,len(payload),prefix,bank_stride,map_stride,c.byref(out))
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
            (root/'pack.bin').write_bytes(b'P'*100)
            (root/'catalog.bin').write_bytes(b'catalog')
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
                tokenizer_directory=str(tokenizer),control_directory=str(controls)),root/'data.h',programs=program_report['source'])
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
            self.assertEqual((binding.banks_offset,binding.maps_offset,binding.owner_bytes),(128,176,4096))
            self.assertEqual((binding.control_banks_offset,binding.control_maps_offset),(208,232))
            self.assertEqual((binding.controls.count,binding.controls.maps,binding.controls.raw_bytes),(1,1,len(raw)))
            self.assertEqual(binding.controls.spans[0].source,128)
            self.assertEqual(binding.source.banks[1].source,4096)
            self.assertEqual(binding.source.aliases[1].va,0x6000001000)
            self.assertTrue(c.addressof(hold)<=c.addressof(binding.source.banks.contents)<c.addressof(hold)+len(raw))

    def test_foreign_or_incomplete_directory_preserves_output(self):
        payload=self.suffix()
        at=LOCATOR.unpack(payload[-LOCATOR.size:])[1]
        for offset in (0,8,12,16,24,44,72,95):
            changed=bytearray(payload);changed[at+offset]^=0x80
            rc,out,_=self.decode(bytes(changed))
            self.assertLess(rc,0)
            self.assertEqual((out.name,out.context,out.vocab),(None,123,456))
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

    def test_invalid_identity_is_rejected_at_publication(self):
        for fields in [dict(name=''),dict(name='bad\0name'),dict(context=0),dict(vocab=0),dict(key=3)]:
            with self.assertRaises(ValueError):
                self.suffix(**fields)


if __name__ == '__main__':
    unittest.main()
