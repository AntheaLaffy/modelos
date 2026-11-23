"""Original profile ranks in the existing immutable Expert records."""
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from models.flash import tier
from tools.paths import paths


class TierProfile(unittest.TestCase):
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
