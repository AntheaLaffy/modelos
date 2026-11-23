"""Native head views over original immutable inputs; no numerical model."""
import mmap
import struct
import unittest

from models.flash.weights import Placement, head_weights


class HeadWeights(unittest.TestCase):
    def test_complete_integer_asset_disambiguates_regular_prefix(self):
        asset = struct.pack('<96i', *range(96))
        place = object.__new__(Placement)
        place.raw_bytes = mmap.mmap(-1, 4096)
        self.addCleanup(place.raw_bytes.close)
        place.raw = [(0, 2048, 0x10000), (2048, 2048, 0x20000)]
        place.raw_bytes[256:320] = asset[:64]
        place.raw_bytes[2304:2304+len(asset)] = asset
        self.assertEqual(place.contents({'ids': (asset[:64], 0)}), {})
        self.assertEqual(place.asset(asset), 0x20100)
        place.raw_bytes[256:256+len(asset)] = asset
        self.assertEqual(place.asset(asset), 0)
        self.assertEqual(place.asset(b''), 0)

    def test_original_subset_gather_names_all_three_views(self):
        ids = struct.pack('<7i', 13, 19, 20, 23, 25, 28, 31)
        window = bytes(range(64))
        objects = {
            'tensor/output.weight': dict(shape=[256, 32], dtype=14,
                logical=8192, bytes=32*210, source=1),
            'source/model.gguf': dict(source=1, logical=4096),
            'source/mtp/rt/draft_vocab.bin': dict(source=2, logical=1<<30, bytes=len(ids)),
        }
        calls = []
        class Pack:
            def lookup(self, path):
                self_path = 'mtp/rt/draft_vocab.bin'
                if path != self_path:
                    raise AssertionError(path)
                return ids
            def file_range(self, path, offset, n):
                calls.append((path, offset, n))
                return window
        class Place:
            def logical(self, offset, size):
                return 0x10000 if (offset, size) == (8192, 32*210) else 0
            def contents(self, heads):
                if heads != {'draft_head': (window, 0)}:
                    raise AssertionError(heads)
                return {'draft_head': 0x20000}
            def asset(self, data):
                if data != ids:
                    raise AssertionError(data)
                return 0x30000
        expected = [(0, 0x10000, 256, 32, 14),
                    (0, 0x20000, 256, 7, 14), (0x30000, 0, 7, 1, 26)]
        self.assertEqual(head_weights(Pack(), objects, Place(),
            ['--unrelated', 'value', '--mtp', '/model/mtp/rt']), expected)
        self.assertEqual(calls, [('model.gguf', 4096+13*210, 64)])
        self.assertEqual(head_weights(Pack(), objects, Place(), []),
                         [expected[0], None, None])
        del objects['source/mtp/rt/draft_vocab.bin']
        self.assertEqual(head_weights(Pack(), objects, Place(),
            ['--mtp', '/model/mtp/rt']), [expected[0], None, None])
        self.assertIsNone(head_weights(Pack(), {}, Place(), []))


if __name__ == '__main__':
    unittest.main()
