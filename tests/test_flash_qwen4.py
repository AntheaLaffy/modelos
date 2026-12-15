"""Qwen4-35B-A3B Image inputs: GGUF metadata arrays, fused tensor parts, PLE table."""
import struct
import unittest
from pathlib import Path

from models.flash import weights
from kernels.capture.image.catalog import tensor_bytes

# qwen4exp.ple.head_vocab_sizes of the model's GGUF header.
VOCAB = [10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
         10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339]
GEOMETRY = dict(hk=16, s=128, zv=4096, hv=32, lr=256, hc=4)
META = {'qwen4exp.ple.' + k: v for k, v in weights.PLE_HASH.items()}
META.update({'qwen4exp.ple.head_vocab_sizes': VOCAB, 'qwen4exp.embedding_length_per_layer_input': 128,
             'qwen4exp.ple.head_offsets': [sum(VOCAB[:i]) for i in range(16)]})


class Pack:
    def __init__(self, data):
        self.data = data

    def file_range(self, path, offset, size):
        return self.data[offset:offset + size]


class Qwen4Image(unittest.TestCase):
    def test_numeric_arrays_are_read(self):
        key = b'k'
        data = (struct.pack('<4sIQQ', b'GGUF', 3, 0, 1) + struct.pack('<Q', len(key)) + key
                + struct.pack('<IIQ', 9, 10, 3) + struct.pack('<3Q', 1, 2, 3))
        self.assertEqual(weights.metadata(Pack(data), 'x'), {'k': [1, 2, 3]})

    def test_fused_tensors_split_into_contiguous_row_extents(self):
        shapes = {'attn_qkv_gate.weight': ([2048, 12288], 13, (8192, 4096)),
                  'ssm_beta_alpha.weight': ([2048, 64], 8, (32, 32)),
                  'hc_ffn_down_inject.weight': ([8192, 260], 8, (256, 4))}
        objects = {}
        for i, (role, (shape, dtype, _)) in enumerate(shapes.items()):
            objects[f'tensor/blk.2.{role}'] = dict(logical=i << 40, bytes=tensor_bytes(dtype, shape),
                                                  shape=shape, dtype=dtype, key=b'k')
        weights.split_fused(objects, GEOMETRY)
        for role, (shape, dtype, rows) in shapes.items():
            whole = objects[f'tensor/blk.2.{role}']
            first, second = [objects[f'tensor/blk.2.{part}'] for part, _ in weights.FUSED[role]]
            row = tensor_bytes(dtype, [shape[0], 1])
            self.assertEqual((first['shape'], second['shape']), ([shape[0], rows[0]], [shape[0], rows[1]]))
            self.assertEqual(first['logical'], whole['logical'])
            self.assertEqual(second['logical'], whole['logical'] + rows[0] * row)
            self.assertEqual(first['bytes'] + second['bytes'], whole['bytes'])
        broken = {'tensor/blk.0.ssm_beta_alpha.weight': dict(logical=0, bytes=tensor_bytes(8, [2048, 63]),
                                                           shape=[2048, 63], dtype=8)}
        with self.assertRaises(ValueError):
            weights.split_fused(broken, GEOMETRY)

    def test_draft_block_is_not_a_main_layer(self):
        meta = {f'qwen4exp.{key}': 1 for _, key in weights.GEOMETRY}
        meta.update({'qwen4exp.block_count': 41, 'qwen4exp.nextn_predict_layers': 1})
        self.assertEqual(weights.model_geometry(meta, 'qwen4exp')['layers'], 40)
        del meta['qwen4exp.nextn_predict_layers']
        self.assertEqual(weights.model_geometry(meta, 'qwen4exp')['layers'], 41)

    def test_ple_table_comes_from_the_model(self):
        self.assertEqual(weights.ple_vocab(META, 'qwen4exp', 2048), VOCAB)
        self.assertIsNone(weights.ple_vocab({}, 'flash', 2560))
        for bad in (dict(META, **{'qwen4exp.ple.eos_token_id': 1}),
                    dict(META, **{'qwen4exp.embedding_length_per_layer_input': 160})):
            with self.assertRaises(ValueError):
                weights.ple_vocab(bad, 'qwen4exp', 2048)
        # 128 values of IQ4_NL: four 18-byte blocks, so a 72-byte row.
        self.assertEqual(tensor_bytes(20, [128]), 72)


FIRST = Path('/local-nvme/models/gguf/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf')


@unittest.skipUnless(FIRST.exists(), 'real Qwen4-35B-A3B weights are not on this host')
class RealHeader(unittest.TestCase):
    def test_geometry_and_ple_table_of_the_shipped_file(self):
        with FIRST.open('rb') as stream:
            pack = type('File', (), {'file_range': lambda _, path, at, n: (stream.seek(at), stream.read(n))[1]})()
            meta = weights.metadata(pack, str(FIRST))
        geometry = weights.model_geometry(meta, meta['general.architecture'])
        self.assertEqual((geometry['layers'], geometry['experts'], geometry['zv']), (40, 256, 4096))
        self.assertEqual(weights.ple_vocab(meta, 'qwen4exp', geometry['n']), VOCAB)


if __name__ == '__main__':
    unittest.main()
