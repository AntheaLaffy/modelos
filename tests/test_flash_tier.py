"""Original profile ranks in the existing immutable Expert records."""
import importlib.util
import json
import subprocess
import struct
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from models.flash import tier
from tools.paths import paths


class TierProfile(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        subprocess.run(['cargo','build','--manifest-path','models/Cargo.toml','--example','flash-image-decoder'],check=True)
        cls.decoder=paths['build']/'cargo/debug/examples/flash-image-decoder'

    def test_native_formats_and_disk_absence_use_original_library_and_typed_reader(self):
        from kernels.capture.expert_format import formats
        from kernels.capture.image.catalog import tensor_bytes
        spec=importlib.util.spec_from_file_location('profile_writer',paths['offload_source']/'tools/make_profile.py')
        reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
        geometry=dict(layers=2,experts=3,n=1024,ff=256)
        shapes=[(8,8,1024,256),(23,14,1024,256)]
        objects={'tensor/per_layer_token_embd.weight':dict(key=1)}
        for layer,(gu,down,n,ff) in enumerate(shapes):
            for role,kind,shape in [('gate',gu,[n,ff,3]),('up',gu,[n,ff,3]),('down',down,[ff,n,3])]:
                objects[f'tensor/blk.{layer}.ffn_{role}_exps.weight']=dict(key=len(objects)+1,dtype=kind,shape=shape,bytes=tensor_bytes(kind,shape))
        expected=formats(shapes)
        with TemporaryDirectory() as directory:
            directory=Path(directory);profile=directory/'profile.bin'
            reader.write_profile(profile,[(1,2),(0,1),(1,0)],3)
            # There is deliberately no source_state, Initial, captured map or pointer.
            payload=tier.encode({},geometry,objects,native=True,arguments=['--expert-profile',str(profile)])
            path=directory/'experts.bin';path.write_bytes(payload)
            out=json.loads(subprocess.check_output([str(self.decoder),'--experts',str(path)],text=True))
            self.assertEqual((out['layers'],out['experts'],out['empty'],out['disk_initialization']),(2,3,6,True))
            self.assertEqual(out['formats'],[list(row) for row in expected])
            self.assertEqual(out['preferred'],[0,2,0,3,0,1])
            h=tier.HEADER.unpack_from(payload)
            for layer in range(2):
                for expert in range(3):
                    row=tier.INITIAL.unpack_from(payload,h[8]+(layer*3+expert)*tier.INITIAL.size)
                    self.assertEqual(row[:9],(0,0,0,-1,0,0,0,0,0))
                    self.assertEqual(row[9],expected[layer][9])
            # New absence must not become a claimed old mapping or residency.
            for at,value in ((8,1),(h[8],1),(h[8]+12,0),(h[8]+32,0x8000)):
                broken=bytearray(payload);struct.pack_into('<I',broken,at,value);path.write_bytes(broken)
                result=subprocess.run([str(self.decoder),'--experts',str(path)],capture_output=True,text=True)
                self.assertNotEqual(result.returncode,0)

    def test_original_profile_order_reaches_preferred_without_changing_backing(self):
        spec = importlib.util.spec_from_file_location(
            'original_profile_writer', paths['offload_source']/'tools/make_profile.py')
        original = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(original)
        with TemporaryDirectory() as directory:
            directory = Path(directory)
            profile = directory/'profile.bin'
            original.write_profile(profile, [(1, 2), (0, 1), (1, 0)], 3)
            shape = [8, 4, 0, 0, 0, 0, 32, 16, 128, 256, 128, 384,
                     0x90000, 0xa0000, 0, 0, 0, 0, 0, 128]
            rows = [dict(layer=layer, seq=9, shape=shape, experts=[
                dict(ram=0, gpu=0x10000+(layer*3+e)*4096, slot=e)
                for e in range(3)]) for layer in range(2)]
            state = directory/'state.json'
            state.write_text(json.dumps(dict(tier_maps=rows)))
            manifest = dict(source_state=str(state), initial='load', initial_seq=9)
            objects = {'tensor/per_layer_token_embd.weight': dict(key=1)}
            for layer in range(2):
                for name, dims in [('gate', [8, 4, 3]), ('up', [8, 4, 3]),
                                   ('down', [4, 8, 3])]:
                    objects[f'tensor/blk.{layer}.ffn_{name}_exps.weight'] = dict(
                        key=len(objects)+1, dtype=0, shape=dims)
            initial = SimpleNamespace(cp=dict(label='load', seq=9),
                                      binding=lambda address, size, ram: (42, address))
            geometry = dict(layers=2, experts=3, n=8, ff=4)
            with patch.object(tier, 'Initial', return_value=initial):
                legacy = tier.encode(manifest, geometry, objects)
                ranked = tier.encode(manifest, geometry, objects, arguments=[
                    '--irrelevant', 'unchanged', '--expert-profile', str(profile)])
            header = tier.HEADER.unpack_from(ranked)
            self.assertEqual(header, tier.HEADER.unpack_from(legacy))
            start = header[8]
            preferred = []
            for number in range(6):
                at = start+number*tier.INITIAL.size
                before = tier.INITIAL.unpack_from(legacy, at)
                after = tier.INITIAL.unpack_from(ranked, at)
                self.assertEqual(after[:-2], before[:-2])
                self.assertEqual((before[-2], after[-1]), (0, before[-1]))
                preferred.append(after[-2])
            self.assertEqual(preferred, [0, 2, 0, 3, 0, 1])

    def test_unprofiled_source_keeps_legacy_zero_preference(self):
        self.assertEqual(tier.profile_ranks(['--expert-cache', 'auto'], 512), {})


if __name__ == '__main__':
    unittest.main()
