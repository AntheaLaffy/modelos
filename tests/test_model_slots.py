"""Slot-family input descriptors stay separate from emitted reset spans."""
from pathlib import Path
import struct
import tempfile
import unittest

from kernels.capture.image.initializers import slot_map

SLOTS = 4  # This fixture declares its slot count; production reads the source recipe.


class StrataSlotMap(unittest.TestCase):
    def test_zero_raw_and_pack_families_keep_input_kind_and_slot_order(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);raw=root/'raw.bin'
            raw.write_bytes(b'ABCD'*(SLOTS+1))
            banks=[dict(allocation=i,backing_bytes=4096,host_bank=None,
                aliases=[dict(va=0x10000+i*4096,bytes=4096)]) for i in range(SLOTS+1)]
            (root/'controls.bin').write_bytes(struct.pack('<Q',0x10008))
            for kind in ('zero','raw','pack'):
                with self.subTest(kind=kind):
                    spans=[dict(allocation=i,offset=0,bytes=4,kind=kind,
                        source=4*i if kind=='raw' else 0) for i in range(SLOTS+1)]
                    model=dict(raw=str(raw),banks=banks,spans=spans)
                    expected=[] if kind=='pack' else [(0x10000,4096,
                        [0x10000+i*4096 for i in range(1,SLOTS)])]
                    self.assertEqual(slot_map(model,dict(control_directory=str(root)),SLOTS),expected)

    def test_different_initial_raw_data_is_not_a_relocatable_slot_family(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);raw=root/'raw.bin'
            raw.write_bytes(b'ABCD'*SLOTS+b'WXYZ')
            banks=[dict(allocation=i,backing_bytes=4096,host_bank=None,
                aliases=[dict(va=0x10000+i*4096,bytes=4096)]) for i in range(SLOTS+1)]
            spans=[dict(allocation=i,offset=0,bytes=4,kind='raw',source=4*i)
                   for i in range(SLOTS+1)]
            (root/'controls.bin').write_bytes(struct.pack('<Q',0x10000))
            self.assertEqual(slot_map(dict(raw=str(raw),banks=banks,spans=spans),
                dict(control_directory=str(root)),SLOTS),[])


if __name__=='__main__':unittest.main()
