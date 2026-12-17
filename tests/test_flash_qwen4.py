"""Qwen4-35B-A3B Image inputs: GGUF metadata arrays, fused tensor parts, PLE table."""
import collections
import json
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from kernels.capture.image import initializers
from models.flash import bf16, live, tier, weights
from models.flash.prompt import encode
from kernels.capture.image.catalog import tensor_bytes

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import gguf_catalog

# qwen4exp.ple.head_vocab_sizes of the model's GGUF header.
VOCAB = [10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
         10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339]
GEOMETRY = dict(hk=16, s=128, zv=4096, hv=32, lr=256, hc=4)
META = {'qwen4exp.ple.' + k: v for k, v in weights.PLE_HASH.items()}
META.update({'qwen4exp.ple.head_vocab_sizes': VOCAB, 'qwen4exp.embedding_length_per_layer_input': 128,
             'qwen4exp.ple.head_offsets': [sum(VOCAB[:i]) for i in range(16)]})


class Pack:
    """Plain files laid out back to back, as an ext4 disk would hold them."""

    def __init__(self, data, root=None):
        self.data, self.root, self.sector = data, root, 0

    def file_range(self, path, offset, size):
        if self.root is None:
            return self.data[offset:offset + size]
        with (self.root / path).open('rb') as stream:
            stream.seek(offset)
            return stream.read(size)

    def layout(self, path):
        size = len(self.data) if self.root is None else (self.root / path).stat().st_size
        self.sector += -(-size // 512)
        return size, [(0, self.sector - -(-size // 512), size)]


class Bf16Conversion(unittest.TestCase):
    def blocks(self):
        import random
        rng = random.Random(7)
        half = lambda: struct.pack('<e', rng.uniform(-3, 3))
        return {
            0: (struct.pack('<6f', 1.0, -0.0, 1.00390625, 1.01171875, float('inf'), 1e-45), 6),
            1: (struct.pack('<5e', 1.5, -2.25, 6e-8, 65504.0, 0.1), 5),
            8: (half() + bytes(rng.randrange(256) for _ in range(32)), 32),
            14: (bytes(rng.randrange(256) for _ in range(208)) + half(), 256)}

    def test_native_and_python_paths_agree_bit_for_bit(self):
        for dtype, (raw, n) in self.blocks().items():
            out = bf16.to_bf16(dtype, raw, n)
            self.assertEqual(out, bf16.to_bf16(dtype, raw, n, native=False), dtype)
        self.assertEqual(struct.unpack('<6H', bf16.to_bf16(0, *self.blocks()[0])), (0x3f80, 0x8000, 0x3f80, 0x3f82, 0x7f80, 0))
        self.assertEqual(struct.unpack('<2H', bf16.to_bf16(1, *self.blocks()[1])[:4]), (0x3fc0, 0xc010))
        with self.assertRaises(ValueError):
            bf16.to_bf16(30, b'\0\0', 1)

    def test_quantized_blocks_follow_ggml_layout(self):
        q8 = struct.pack('<e', 0.5) + bytes(range(32))
        self.assertEqual(struct.unpack('<32H', bf16.to_bf16(8, q8, 32))[:3], (0, 0x3f00, 0x3f80))
        # Q6_K: every 6-bit value 8-32=-24, scale 2, d=1 -> every element -48.0.
        q6 = bytes([0x88] * 128) + bytes(64) + bytes([2] * 16) + struct.pack('<e', 1.0)
        self.assertEqual(set(struct.unpack('<256H', bf16.to_bf16(14, q6, 256))), {0xc240})

    def test_source_payload_is_virtual_without_a_stream(self):
        import io
        for stream in (None, io.BytesIO()):
            place = weights.Source(1 << 20, stream)
            ref = place.add_payload('a', 8, ('blk', '0'), lambda: bytes(range(8)))
            place.add_payload('b', 4, ('blk', '0'), lambda: b'wxyz')
            self.assertEqual((ref.alias, ref.offset), (0, 0))
            bank = place.groups[('blk', '0')]
            self.assertEqual([(s[1], s[3]) for s in bank['spans']], [(8, 1), (4, 1)])
            self.assertEqual(place.payload_bytes if stream is None else stream.tell(), 4096 + 4)
            self.assertEqual(bank['spans'][1][2], 4096)
        self.assertEqual(stream.getvalue()[:8], bytes(range(8)))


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

    def test_gguf_files_become_a_source_catalog(self):
        def string(text):
            return struct.pack('<Q', len(text)) + text.encode()
        tensors = [('a.weight', [32, 4], 8, 0), ('b.weight', [32], 8, 160)]
        head = struct.pack('<4sIQQ', b'GGUF', 3, 2, 0) + b''.join(
            string(n) + struct.pack('<I', len(d)) + struct.pack('<%dQ' % len(d), *d) + struct.pack('<IQ', t, o)
            for n, d, t, o in tensors)
        data = head + bytes(-len(head) % 32) + bytes(160 + 34)
        pack = Pack(data)
        catalog, names = gguf_catalog.build(pack, ['m.gguf'], 4096)
        self.assertEqual((names['logical_bytes'], len(names['objects'])), (len(data), 3))
        for name, shape, dtype, offset in tensors:
            row = names['objects']['tensor/' + name]
            self.assertEqual((row['shape'], row['dtype'], row['logical']), (shape, dtype, -(-len(head) // 32) * 32 + offset))
        self.assertEqual(names['objects']['source/m.gguf']['bytes'], len(data))

    @unittest.skipUnless(shutil.which('mke2fs'), 'mke2fs is not installed')
    def test_catalog_of_a_real_ext4_disk(self):
        from kernels.capture.image.ext4 import Ext4
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'src'
            (root / 'd').mkdir(parents=True)
            # 700 MiB spans five extents, so the inode's extent tree gains a level.
            blob = bytes(range(256)) * 4096
            with (root / 'd/big.bin').open('wb') as out:
                for _ in range(700):
                    out.write(blob)
            disk = Path(tmp) / 'pack.img'
            subprocess.run(['mke2fs', '-q', '-t', 'ext4', '-b', '4096', '-d', str(root), str(disk), '1G'], check=True)
            size, extents = Ext4(str(disk)).layout('d/big.bin')
            self.assertEqual(size, 700 << 20)
            self.assertGreater(len(extents), 4)
            with disk.open('rb') as raw:
                for offset, sector, n in extents:
                    raw.seek(sector * 512)
                    m = min(n, len(blob))
                    self.assertEqual(raw.read(m), (blob * 2)[offset % len(blob):][:m])
            self.assertEqual(sum(n for *_, n in extents), size)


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


def flash_image_decoder():
    build = subprocess.run(['cargo', 'build', '--manifest-path', 'models/Cargo.toml', '--example',
                            'flash-image-decoder', '--message-format=json'],
                           check=True, capture_output=True, text=True)
    return next(Path(row['executable']) for line in build.stdout.splitlines()
                if (row := json.loads(line)).get('target', {}).get('name') == 'flash-image-decoder'
                and row.get('executable'))


SHARDS = [FIRST, FIRST.with_name(FIRST.name.replace('00001', '00002'))]


@unittest.skipUnless(all(f.exists() for f in SHARDS), 'real Qwen4-35B-A3B weights are not on this host')
class RealCatalog(unittest.TestCase):
    def test_shards_catalogue_prepare_and_load(self):
        pack = Pack(b'', FIRST.parent)
        catalog, names = gguf_catalog.build(pack, [f.name for f in SHARDS], 32 << 30)
        self.assertEqual(len(names['objects']), 914)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'catalog.json'
            path.write_text(json.dumps(names))
            with patch.object(weights, 'Ext4', lambda _: pack), \
                    patch.object(weights, 'encode', wraps=weights.encode) as encoded:
                binding, report = weights.prepare('pack', path, execution={}, native_rotary=True,
                                                  arguments=['--max-context', '262144'])
        self.assertEqual((report['layers'], report['tensors']), (40, 900))
        table, globals_ = encoded.call_args.args[:2]
        dense = [row[weights.ROLES.index(r)] for row in table for r in weights.BF16_ROLES]
        dense += [globals_[weights.GLOBALS.index(g)] for g in weights.BF16_GLOBALS]
        dense = [w for w in dense if w is not None]
        self.assertGreater(len(dense), 200)
        for data, native, _, _, kind in dense:
            self.assertEqual((bool(data), native, kind), (True, 0, 30))
        self.assertFalse({n for n in report['from_disk'] if n.split('.', 2)[-1] in weights.BF16_ROLES | weights.BF16_GLOBALS})
        self.assertEqual(initializers.main_expert_types(names['objects'], 40), {12, 23})
        self.assertTrue(tier.native_catalogue(report['geometry'], names['objects']))
        self.assertTrue(live.native(report['geometry'], ['--max-context', '262144'], cache_blob=0))
        # Without --mtp the binding carries no draft block; the typed Image reader accepts it.
        decoder = flash_image_decoder()
        prompt = encode([b'a', b'b'], [(0, 'mmq'), (0, 'fixup'), (0, 'quantize')], [(8, 0, 64, 128, 256, 1, 16384, 0, 0, 1)], [(2, 2)],
                        nv_module=0, nv_asm=1, chunk=2949, parallel=False, weights=binding)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'prompt.bin'
            path.write_bytes(prompt)
            run = subprocess.run([str(decoder), '--prompt', str(path)], capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr)
        decoded = json.loads(run.stdout)
        self.assertEqual(decoded['rotary_table_bytes'], 262144 * 256)


if __name__ == '__main__':
    unittest.main()


# The retained module of Strata's iq_kernels.cu (module 58 of the captured run).
CUBINS = sorted(Path('/workspaces/build/core-strata/runs').glob('*/kernels/module-*-58.cubin'))[:1]


@unittest.skipUnless(CUBINS, 'retained Strata kernel modules are not on this host')
class WideGateUp(unittest.TestCase):
    def test_roles_are_dynamic_and_resolve_to_retained_kernels(self):
        from models.flash import programs
        self.assertFalse({r[0] for r in programs.NATIVE_WIDE_GU_KERNELS} & {r[0] for r in programs.STABLE_KERNELS})
        names = {f for c in CUBINS for f in programs.functions(c.read_bytes())}
        for role, space, ident, targs, *_ in programs.NATIVE_WIDE_GU_KERNELS:
            self.assertTrue(any(f.startswith('_ZN' + space) and f'{len(ident)}{ident}{targs}E' in f for f in names), role)


class AssemblyRecipe(unittest.TestCase):
    def test_recipe_repoints_the_flash_source_without_speculation(self):
        import qwen4_image
        cubins = ['/c/qwen4_decode.cubin', '/c/qwen4_ple.cubin', '/c/qwen4_mmq.cubin']
        data = qwen4_image.recipe('/p.raw', '/cat', ['a-1.gguf', 'a-2.gguf'], '/tok', cubins)['offload_data']
        self.assertEqual((data['source_pack'], data['source_catalog'], data['tokenizer_directory']),
                         ('/p.raw', '/cat/catalog.bin', '/tok'))
        self.assertEqual(data['prefill_kernel_modules'][-3:], cubins)
        arguments = data['arguments']
        self.assertTrue({'--mtp', '--spec', '--spec-min-p', '--expert-profile'}.isdisjoint(arguments))
        self.assertEqual(arguments[arguments.index('--native') + 1], '/model/a-1.gguf')
        self.assertEqual(arguments[arguments.index('--ple-gguf') + 1], '/model/a-2.gguf')
        self.assertEqual(arguments[arguments.index('--max-context') + 1], '262144')
        for batch, expected in ((None, 4), (2, 2)):
            data = qwen4_image.recipe('/p.raw', '/cat', ['a-1.gguf', 'a-2.gguf'], '/tok', cubins, *([batch] if batch else []))['offload_data']
            arguments = data['arguments']
            self.assertEqual(arguments.count('--batch'), 1)
            self.assertEqual(arguments[arguments.index('--batch') + 1], str(expected))
            blob = live.native(collections.defaultdict(int), arguments, cache_blob=0)
            self.assertEqual(live.HEADER.unpack_from(blob)[4], expected)


class TokenizerReceipt(unittest.TestCase):
    def test_plain_directory_with_nested_text_config(self):
        import qwen4_image
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / 'config.json').write_text(json.dumps(dict(text_config=dict(vocab_size=248320, bos_token_id=248044, eos_token_id=248046))))
            receipt = qwen4_image.tokenizer_receipt(d)
        self.assertEqual((receipt['model'], receipt['vocab'], receipt['bos'], receipt['eos'], receipt['tokenizer']),
                         (Path(d).name, 248320, 248044, 248046, d + '/tokenizer.json'))

    def test_assemble_reads_the_parts_receipt_when_stdout_is_empty(self):
        import qwen4_image
        def run(argv, **_):
            out = Path(argv[argv.index('--output') + 1]) if '--output' in argv else None
            if 'parts' in argv:
                (out / 'flash-parts.json').parent.mkdir(exist_ok=True)
                (out / 'flash-parts.json').write_text(json.dumps(dict(path='/p/flash-parts.raw')))
            return subprocess.CompletedProcess(argv, 0, json.dumps(dict(programs=None, initializer='/i')) if 'flash' in argv else '')
        with tempfile.TemporaryDirectory() as d, patch('qwen4_kernels.build', return_value=[]), patch('subprocess.run', run):
            (Path(d) / 'tok').mkdir()
            (Path(d) / 'tok/image.json').write_text('{}')
            receipt = qwen4_image.assemble('/pack', ['a', 'b'], Path(d) / 'tok', Path(d) / 'out')
        self.assertEqual(receipt['model_disks'][1]['path'], '/p/flash-parts.raw')

    def test_cli_reports_an_existing_output_directory_as_json_error(self):
        import qwen4_image
        with tempfile.TemporaryDirectory() as d, patch('sys.stdout'), patch('sys.stderr') as err, patch(
                'sys.argv', ['qwen4_image.py', '--pack', 'p', '--gguf', 'a', '--gguf', 'b', '--tokenizer', d, '--output', d]):
            self.assertEqual(qwen4_image.main(), 1)
        self.assertIn('error', ''.join(c.args[0] for c in err.write.call_args_list))


class ArchRecords(unittest.TestCase):
    def test_graphs_and_recipe_of_the_geometry_without_a_draft(self):
        from tools.arch import flash
        g = dict(layers=40, n=2048, hc=4, lr=256, s=128, hk=16, hv=32, zv=4096, conv=4, experts=256, top_k=8,
                 ff=512, heads=16, kv_heads=2, head_dim=256, idx_heads=0, idx_dim=0, idx_top_k=0,
                 attention_interval=4, rope_dims=64, eps=0)
        records = flash.records(g, 0, chunk=512, ple_scale=0, mmq=[], roles={})
        self.assertEqual(len(records), 97)
        self.assertTrue(all(records[:5] + records[-10:-8] + records[-3:]))
        self.assertFalse(any(records[-8:-3]))


NVCC = Path('/workspaces/modelos/assets/cuda-13.5.0/bin/nvcc')


@unittest.skipUnless(NVCC.exists() and Path('/workspaces/modelos/baselines/strata/src').is_dir(),
                     'nvcc and the Strata sources are not on this host')
class Qwen4DecodeKernels(unittest.TestCase):
    def test_built_modules_resolve_every_dynamic_role(self):
        import qwen4_kernels
        from models.flash import programs
        with tempfile.TemporaryDirectory() as tmp:
            names = {f for c in qwen4_kernels.build(tmp) for f in programs.functions(c.read_bytes())}
        self.assertFalse({r[0] for r in programs.NATIVE_QWEN4_KERNELS} & {r[0] for r in programs.STABLE_KERNELS})
        for role, space, ident, targs, source in programs.NATIVE_QWEN4_KERNELS:
            hits = [f for f in names if f.startswith('_ZN' + space) and source in f and f'{len(ident)}{ident}{targs}' in f]
            self.assertTrue(hits, role)

    def test_prepare_packs_the_two_shard_model_with_every_built_role(self):
        from models.flash import programs
        source = json.loads(Path('kernels/capture/image/flash-source.json').read_text())['offload_data']
        retained = [source['prefill_executable'], *source['prefill_gemm_modules'], *source['prefill_kernel_modules']]
        if not all(Path(p).is_file() for p in retained) or not all(f.exists() for f in SHARDS):
            self.skipTest('retained Strata modules or the real Qwen4-35B-A3B weights are not on this host')
        import qwen4_kernels
        pack = Pack(b'', FIRST.parent)
        catalog, names = gguf_catalog.build(pack, [f.name for f in SHARDS], 32 << 30)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / 'catalog.json').write_text(json.dumps(names))
            with patch.object(weights, 'Ext4', lambda _: pack):
                binding, report = weights.prepare('pack', tmp / 'catalog.json', execution={}, native_rotary=True,
                                                  arguments=['--max-context', '262144'])
            built = qwen4_kernels.build(tmp / 'cubins')
            payload, _, summary = programs.prepare(
                source['prefill_executable'], tmp, initializers.main_expert_types(names['objects'], 40),
                source['prefill_gemm_modules'], chunk=2949, weights=binding,
                kernel_modules=[*source['prefill_kernel_modules'], *built])
            decoded = subprocess.run([str(flash_image_decoder()), '--prompt', str(payload)], capture_output=True, text=True)
            self.assertEqual(decoded.returncode, 0, decoded.stderr)
            image = json.loads(decoded.stdout)
            self.assertEqual(image['kernels'], summary['kernels'])
            for role, space, ident, targs, source in programs.NATIVE_QWEN4_KERNELS:
                self.assertTrue(any(source in n and f'{len(ident)}{ident}{targs}' in n for n in image['names']), role)
            self.assertTrue(any(n.startswith('_Z9mul_mat_qIL9ggml_type12E') for n in image['names']))
            # Roles with a Qwen4 build (prefill, QSA attention) resolve to it, not to the Flash-Next module.
            roles = [row[0] for row in programs.STABLE_KERNELS]
            for role in ('route16', 'swiglu_pair', 'moe_combine', 'split_q', 'gate_attn', 'prompt_attn', 'native_attn_chunks_1'):
                self.assertIn('_qwen4_', image['names'][roles.index(role)], role)


class FlashParts(unittest.TestCase):
    """The build's graph refresh and identity read accept a 40-layer v7 Image without a draft."""

    def test_graphs_and_identity_of_a_ple_image_without_a_draft(self):
        from kernels.capture.image.flash_parts import model_identity, prepare
        from models.flash.weights import GEOMETRY as FIELDS, GLOBALS, ROLES
        from tests.support.flash_image import programs, source_catalog, tensors
        from tests.support.flash_image import encode as footer
        from tests.test_flash_parts import inputs
        from tools.arch.flash import catalogue, from_weights
        geometry = dict(zip((f for f, _ in FIELDS), (40, 2048, 4, 256, 128, 16, 32, 4096, 4, 256, 8, 512,
                                                      16, 2, 256, 4, 128, 512, 4, 64)))
        row = [(0x2000, 0, 2048, 1, 0)] + [None] * (len(ROLES) - 1)
        data = weights.encode([row] * 40, [(0x1000, 0, 2048, 512, 0)] * len(GLOBALS), [], geometry,
                              eps=1e-6, rope_base=1e7, ple_scale=0x3d000000, attn_scale=0x3d3504f3,
                              blocks=[(8, 32, 34)], aliases=[(1, 1 << 32)], ple_vocab=VOCAB,
                              execution=dict(rotary=dict.fromkeys((*weights.ROTARY_FIELDS, 'mrope', 'cos', 'sin'), 0), ple_conv=0, gdn_conv_offset=0))
        self.assertEqual(struct.unpack_from('<8sI', data), (b'MOSWGT01', 7))
        live = bytearray(1024)
        struct.pack_into('<I', live, 24, 8)
        struct.pack_into('<I', live, 720, 1)
        graphs = from_weights(data, 4096, 4, chunk=512, live=bytes(live), captured=False,
                              mmq=[(12, 0, 64, 128, 256, 1, 16384, 0, 0, 1)], roles={})
        self.assertTrue(all(graphs[-3:]))
        self.assertEqual(graphs[-6:-3][2:], [b''])
        self.assertEqual(len(catalogue(graphs, 0)) % 8, 0)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pack, code, init = inputs(root)
            parts = prepare(pack, code, init, root / 'parts')
            self.assertEqual(model_identity(parts)['name'], 'Flash')
