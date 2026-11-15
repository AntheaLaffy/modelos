"""Decode original wait ABIs without inventing replacement semantics."""
import struct
import unittest

from kernels.capture.offload.wait_map import decode


class WaitMap(unittest.TestCase):
    def test_plain_and_copy_have_different_flag_offsets(self):
        raw = bytearray(64)
        struct.pack_into('<QI', raw, 0, 0x10000, 7)
        self.assertTrue(decode(['wait_flag_ge_kernel'], raw)['active_wait'])
        copy = decode(['copy_rows_from_mapped_kernel'], raw)
        self.assertFalse(copy['active_wait'])  # dst/src are not a wait flag
        struct.pack_into('<QI', raw, 40, 0x20000, 9)
        copy = decode(['copy_rows_from_mapped_kernel'], raw)
        self.assertEqual((copy['flag'], copy['value']), (0x20000, 9))
        self.assertTrue(copy['retains_copy_kernel'])

    def test_conditional_and_stamped_side_effects_survive_inventory(self):
        raw = bytearray(64)
        struct.pack_into('<QI', raw, 0, 0x10000, 7)
        struct.pack_into('<QQ', raw, 16, 0x20000, 0x30000)
        conditional = decode(['wait_flag_ge_or_kernel'], raw)
        self.assertEqual((conditional['kind'], conditional['skip']), ('conditional', 0x20000))
        stamped = decode(['wait_flag_ge_stamped_kernel'], raw)
        self.assertEqual((stamped['timestamp_in'], stamped['timestamp_out']), (0x20000, 0x30000))

    def test_ambiguous_code_heads_do_not_choose_an_abi(self):
        for names in [['wait_flag_ge_kernel', 'other'],
                      ['wait_flag_ge_kernel', 'wait_flag_ge_or_kernel']]:
            self.assertEqual(decode(names, None), dict(kind='ambiguous', active_wait=None))
        self.assertIsNone(decode(['unrelated'], None))

    def test_truncated_parameters_are_rejected(self):
        for name, size in [('wait_flag_ge_kernel', 12), ('wait_flag_ge_or_kernel', 24),
                           ('wait_flag_ge_stamped_kernel', 32), ('copy_rows_from_mapped_kernel', 52)]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                decode([name], bytes(size-1))


if __name__ == '__main__':
    unittest.main()
