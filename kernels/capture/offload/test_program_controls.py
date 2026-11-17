# SPDX-License-Identifier: MIT
"""One production control writer, with real indexed source pages."""
import json
from pathlib import Path
import struct
import tempfile
import unittest
from kernels.capture.offload.program_family import controls

class ProgramControls(unittest.TestCase):
    def test_actual_pages_and_final_allocation_metadata(self):
        with tempfile.TemporaryDirectory(prefix="modelos-program-controls-") as temporary:
            d=Path(temporary);data=b"a"*4096+b"b"*4096
            (d/"raw.bin").write_bytes(bytes(4096)+data)
            (d/"pages.bin").write_bytes(struct.pack("<2Q",4096,8192))
            cpu=dict(cpu=0x800000,bytes=8192,memory=7)
            gpu=dict(va=0x10000,bytes=8192,offset=0,memory=7)
            coverage=[dict(mapping=1,index=str(d/"pages.bin"))]
            old=bytearray(32);struct.pack_into("<I",old,24,1<<25)
            selected=dict(label="strata-done-2",gpu_mappings=[gpu],coverage=coverage,
                          allocations=[dict(memory=7,params=bytes(32).hex())],semaphore_pools=[])
            state=dict(raw=str(d/"raw.bin"),cpu_mappings={"1":cpu},
                       allocations=[dict(memory=7,params=old.hex())],
                       checkpoints=[dict(selected,label="strata-model-initial-1"),selected])
            cb=dict(slot=0,va=0x10100,bytes=16)
            programs=dict(programs=[dict(publications=[dict(constant_buffers=[cb])])])
            result=controls(state,programs,d/"controls","run","pack")
            self.assertEqual((d/"controls/controls.bin").read_bytes(),data)
            self.assertEqual(result["objects"][0]["tier"],1)  # actual final allocation, not stale top-level metadata
            self.assertEqual(result["payload_bytes"],8192)
            template=result["templates"][0]
            self.assertEqual(template["constant_buffers"][0]["offset"],256)
            self.assertEqual(template["checkpoint"],"strata-done-2")
            self.assertEqual(template["versions"],[dict(allocation=7,source_offset=0,bytes=8192)])
            # A parameter block inside a copied bank is the bank's own bytes, so it is not copied twice:
            # the count is reported and the control payload stays empty.
            skipped=controls(state,programs,d/"forbidden","run","pack",[(0x10000,8192)])
            self.assertEqual(skipped["constant_buffers_in_program_banks"],1)
            self.assertEqual(skipped["objects"],[])
            self.assertEqual(skipped["payload_bytes"],0)

if __name__ == "__main__":
    unittest.main()
