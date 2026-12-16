"""Original profile ranks in the existing immutable Expert records."""
import importlib.util
import json
import subprocess
import struct
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from models.flash import tier
from tools.paths import paths


class TierProfile(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build=subprocess.run(['cargo','build','--manifest-path','models/Cargo.toml','--example','flash-image-decoder',
                              '--message-format=json'],check=True,capture_output=True,text=True)
        cls.decoder=next(Path(row['executable']) for line in build.stdout.splitlines()
                         if (row:=json.loads(line)).get('target',{}).get('name')=='flash-image-decoder'
                         and row.get('executable'))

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
            self.assertEqual(h[1],3)
            for layer in range(2):
                for expert in range(3):
                    row=tier.INITIAL.unpack_from(payload,h[7]+(layer*3+expert)*tier.INITIAL.size)
                    self.assertEqual(row[:2],(0,-1))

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
            state.write_text(json.dumps(dict(format='modelos-strata-state-v1',tier_maps=rows,
                checkpoints=[dict(label='strata-ready',seq=9)])))
            manifest = dict(source_state=str(state), initial='strata-ready', initial_seq=9)
            objects = {'tensor/per_layer_token_embd.weight': dict(key=1)}
            for layer in range(2):
                for name, dims in [('gate', [8, 4, 3]), ('up', [8, 4, 3]),
                                   ('down', [4, 8, 3])]:
                    objects[f'tensor/blk.{layer}.ffn_{name}_exps.weight'] = dict(
                        key=len(objects)+1, dtype=0, shape=dims)
            geometry = dict(layers=2, experts=3, n=8, ff=4)
            legacy = tier.encode(manifest, geometry, objects)
            ranked = tier.encode(manifest, geometry, objects, arguments=[
                '--irrelevant', 'unchanged', '--expert-profile', str(profile)])
            header = tier.HEADER.unpack_from(ranked)
            self.assertEqual(header[1],3)
            self.assertEqual(header, tier.HEADER.unpack_from(legacy))
            start = header[7]
            preferred = []
            for number in range(6):
                at = start+number*tier.INITIAL.size
                before = tier.INITIAL.unpack_from(legacy, at)
                after = tier.INITIAL.unpack_from(ranked, at)
                self.assertEqual(after[:-1], before[:-1])
                self.assertEqual(before[-1],0)
                preferred.append(after[-1])
            self.assertEqual(preferred, [0, 2, 0, 3, 0, 1])

    def test_unprofiled_native_source_ranks_every_expert_layer_major(self):
        self.assertEqual(tier.profile_ranks(['--expert-cache', 'auto'], 512), {})
        geometry=dict(layers=2,experts=3,n=1024,ff=256)
        objects={'tensor/per_layer_token_embd.weight':dict(key=1)}
        for layer in range(2):
            for role,shape in [('gate',[1024,256,3]),('up',[1024,256,3]),('down',[256,1024,3])]:
                objects[f'tensor/blk.{layer}.ffn_{role}_exps.weight']=dict(key=len(objects)+1,dtype=8,shape=shape,bytes=0)
        from kernels.capture.image import catalog
        objects={k:(dict(v,bytes=catalog.tensor_bytes(v['dtype'],v['shape'])) if 'shape' in v else v) for k,v in objects.items()}
        payload=tier.encode({},geometry,objects,native=True)
        h=tier.HEADER.unpack_from(payload)
        self.assertEqual([tier.INITIAL.unpack_from(payload,h[7]+n*tier.INITIAL.size)[2] for n in range(6)],[1,2,3,4,5,6])


if __name__ == '__main__':
    unittest.main()
