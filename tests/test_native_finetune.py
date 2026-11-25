"""A fine-tune's Image keeps its base Image's Programs; metadata only, no GPU or Image write."""
import json
import math
from pathlib import Path
import tempfile
import unittest

from kernels.capture.image.native_finetune import ROTARY, check_architecture, derived_layout, prepare
from models.qwen3.producer import groups, layout as weight_layout

BASE = Path('/local-nvme/assets/qwen3-0.6b-native-image-runtime-v3-r1')


def weights_for(config):
    """The weights manifest `capture weights` writes for a checkpoint of this configuration."""
    tensors, at = {}, 0
    for sources in groups(config).values():
        for name, shape in sources:
            size = 2 * math.prod(shape)
            tensors[name] = dict(dtype='BF16', shape=shape, data_offsets=[at, at + size])
            at += size
    objects, size = weight_layout(config, tensors, at)
    return dict(format='modelos-native-weights-v1', configuration=config,
                payload=dict(file='weights.bin', bytes=size), objects=objects)


def named(rows):
    return {row['name']: row for row in rows}


@unittest.skipUnless((BASE / 'image.json').is_file(), 'the published 0.6B Image is not on this host')
class FineTuneImage(unittest.TestCase):
    def setUp(self):
        self.model = json.loads((BASE / 'image.json').read_text())

    def test_the_base_configuration_reproduces_the_base_layout(self):
        image = derived_layout(self.model, weights_for(self.model['configuration']))
        base = self.model['layout']
        for key in ('weights_offset', 'weights_bytes', 'rope_offset', 'rope_bytes', 'programs_offset',
                    'programs_bytes', 'tensors', 'programs'):
            self.assertEqual(image[key], base[key], key)

    def test_a_shorter_rotary_table_moves_only_the_program_bank(self):
        config = dict(self.model['configuration'], max_position_embeddings=32768)
        check_architecture(config, self.model['configuration'])
        image = derived_layout(self.model, weights_for(config))
        base = self.model['layout']
        ours, theirs = named(image['tensors']), named(base['tensors'])
        self.assertEqual(ours.pop(ROTARY)['shape'], [32768, config['head_dim']])
        theirs.pop(ROTARY)
        self.assertEqual(ours, theirs)
        shift = base['programs_offset'] - image['programs_offset']
        self.assertEqual(shift, (40960 - 32768) * config['head_dim'] * 4)
        self.assertEqual([dict(row, offset=row['offset'] + shift) for row in image['programs']], base['programs'])

    def test_a_different_weight_pack_or_architecture_is_refused_before_a_write(self):
        weights = weights_for(self.model['configuration'])
        moved = json.loads(json.dumps(weights))
        moved['objects']['model.norm.weight']['offset'] += 4096
        with self.assertRaisesRegex(ValueError, 'layout differs'):
            derived_layout(self.model, moved)
        config = dict(self.model['configuration'], hidden_size=2048)
        with self.assertRaisesRegex(ValueError, 'hidden_size'):
            check_architecture(config, self.model['configuration'])
        with tempfile.TemporaryDirectory() as folder:
            pack = Path(folder) / 'weights'
            pack.mkdir()
            (pack / 'weights.json').write_text(json.dumps(dict(weights, configuration=config)))
            output = Path(folder) / 'image'
            with self.assertRaisesRegex(ValueError, 'architecture differs'):
                prepare(BASE, pack, 'models/catalog/qwen3guard-gen-0.6b.toml', output)
            self.assertFalse(output.exists())


if __name__ == '__main__':
    unittest.main()
