"""Actual Flash Image packer and Rust admission, without device work."""
import ctypes as c
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from serve.image.flash_descriptor import encode, PAGE
from serve.image.strata_data import prepare


class Description(c.Structure):
    _fields_ = [('name', c.c_void_p), ('context', c.c_uint64), ('vocab', c.c_uint32)]


class FlashDescriptor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        subprocess.run(['rustc', '--edition=2021', '--crate-type=cdylib',
                        'serve/gpu-native/tests/image_host.rs', '-Cpanic=abort',
                        '-Copt-level=1', '-o', str(cls.root/'image.so')], check=True)
        cls.native = c.CDLL(str(cls.root/'image.so'))
        cls.native.mos_flash_image_describe.argtypes = [c.c_void_p, c.c_uint64, c.c_uint64, c.c_uint32, c.POINTER(Description)]
        cls.native.mos_flash_image_describe.restype = c.c_int

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def decode(self, payload, capacity=16384, vocab=151936):
        raw = c.create_string_buffer(payload)
        out = Description(None, 123, 456)
        rc = self.native.mos_flash_image_describe(raw, len(payload), capacity, vocab, c.byref(out))
        return rc, out, raw

    def test_actual_producer_publishes_identity_in_its_immutable_initialization_source(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'raw.bin').write_bytes(b'R'*128)
            (root/'pack.bin').write_bytes(b'P'*100)
            (root/'catalog.bin').write_bytes(b'catalog')
            run = root/'run'; run.mkdir()
            (run/'config.json').write_text(json.dumps(dict(args=['--max-context', '16384'])))
            tokenizer = root/'tokenizer'; tokenizer.mkdir()
            (tokenizer/'tokenizer.json').write_bytes(b'vocabulary-bytes')
            (tokenizer/'image.json').write_text(json.dumps(dict(
                tokenizer='tokenizer.json', model='Flash-runtime-model', vocab=151936)))
            manifest = dict(format='modelos-strata-initial-sources-v1', model='Flash-runtime-model',
                producer_commit='retained-producer', source_run=str(run),
                source_pack=str(root/'pack.bin'), source_catalog=str(root/'catalog.bin'),
                source_logical_bytes=100, raw='raw.bin', raw_bytes=128, bytes=4096,
                excluded_expert_allocations=[],
                banks=[dict(allocation=1, backing_bytes=4096, host_bank=None, initial_spans=[[0,4096]],
                            aliases=[dict(va=0x700000000000, offset=0, bytes=4096)])],
                spans=[dict(allocation=1, offset=0, bytes=128, kind='raw', source=0),
                       dict(allocation=1, offset=128, bytes=3968, kind='zero', source=0)])
            (root/'model.json').write_text(json.dumps(manifest))
            payload, report = prepare(dict(manifest=str(root/'model.json'),
                tokenizer_directory=str(tokenizer)), root/'data.h')
            raw = payload.read_bytes()
            self.assertEqual(raw[:-PAGE], b'R'*128+b'vocabulary-bytes')
            rc, description, backing = self.decode(raw)
            self.assertEqual(rc, 0)
            self.assertEqual(c.string_at(description.name), b'Flash-runtime-model')
            self.assertEqual((description.context, description.vocab), (16384,151936))
            self.assertTrue(c.addressof(backing) <= description.name < c.addressof(backing)+len(raw))
            self.assertEqual(report['description'], dict(key=2, name='Flash-runtime-model', context=16384,vocab=151936))
            self.assertEqual(report['raw_bytes'], len(raw))
            self.assertEqual((root/'raw.bin').read_bytes(), b'R'*128)

    def test_foreign_or_incomplete_directory_preserves_output(self):
        payload = b'original'+encode(payload_bytes=8, name='Flash', context=8192, vocab=151936)
        for at in (0, 8, 12, 16, 24, 44, 48, 63):
            changed = bytearray(payload)
            changed[8+at] ^= 0x80
            rc, out, _ = self.decode(bytes(changed))
            self.assertLess(rc, 0)
            self.assertEqual((out.name, out.context, out.vocab), (None,123,456))
        rc, out, _ = self.decode(payload[:-1])
        self.assertLess(rc, 0)
        self.assertEqual(out.context,123)

    def test_admission_uses_actual_program_context_and_embedding_tensor_capacity(self):
        payload = b'original'+encode(payload_bytes=8, name='Flash', context=16384, vocab=151936)
        for context, vocab in [(8192,151936), (16384,248320)]:
            rc, out, _ = self.decode(payload, context, vocab)
            self.assertEqual(rc,-95)
            self.assertEqual((out.name,out.context,out.vocab),(None,123,456))

    def test_invalid_identity_is_rejected_at_publication(self):
        for fields in [dict(name=''), dict(name='bad\0name'), dict(context=0), dict(vocab=0), dict(key=3)]:
            values = dict(payload_bytes=8,name='Flash',context=8192,vocab=151936)
            values.update(fields)
            with self.assertRaises(ValueError):
                encode(**values)


if __name__ == '__main__':
    unittest.main()
