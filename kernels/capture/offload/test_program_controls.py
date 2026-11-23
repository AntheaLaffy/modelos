# SPDX-License-Identifier: MIT
"""One production control writer, with real indexed source pages."""
import json
from pathlib import Path
import struct
import tempfile
import unittest
from kernels.capture.offload.program_family import controls

class ProgramControls(unittest.TestCase):
    def test_full_kernel_body_distinguishes_shared_prologues_without_guessing_aliases(self):
        from kernels.capture.offload.prefill_state import OriginalPrograms
        reader=object.__new__(OriginalPrograms)
        prefix=b'a'*256
        a=prefix+b'b'*256
        b=prefix+b'c'*256
        reader.chunks=[(0x1000,512,0)]
        reader.code=b
        # Instruction payloads here test symbol matching only, not GPU code.
        reader.found={prefix:[('layout0',a,[],[]),('layout1',b,[],[])]}
        self.assertEqual([c[0] for c in reader.kernel_candidates(0x1000)],['layout1'])
        relocated=bytearray(b);relocated[320:328]=b'patched!'
        reader.code=bytes(relocated)
        reader.found={prefix:[('layout0',a,[],[]),('layout1',b,[],[320])]}
        self.assertEqual([c[0] for c in reader.kernel_candidates(0x1000)],['layout1'])
        reader.found={prefix:[('type8',b,[],[320]),('type40',b,[],[320])]}
        self.assertEqual([c[0] for c in reader.kernel_candidates(0x1000)],['type8','type40'])

    def test_publication_parameters_select_their_own_cb0_extent(self):
        from kernels.capture.offload.prefill_state import OriginalPrograms
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'frames.bin'
            path.write_bytes(b'prefix!!first!!!second!!suffix!!')
            reader=object.__new__(OriginalPrograms)
            reader.programs=dict(external_payload=str(path))
            reader.parameter_snapshots=None
            reader.windows=[(0x1000,0x5000,0)]
            reader.params=b'capture-final-values'
            publication=dict(constant_buffers=[
                dict(slot=0,va=0x1000,snapshot=dict(source_offset=8,bytes=8)),
                dict(slot=0,va=0x5000,snapshot=dict(source_offset=16,bytes=8))])
            self.assertEqual(reader.parameter_bytes(publication,0x1000,8),b'first!!!')
            self.assertEqual(reader.parameter_bytes(publication,0x5000,8),b'second!!')
            self.assertIsNone(reader.parameter_bytes(publication,0x2000,8))
            unavailable=dict(constant_buffers=[dict(slot=0,va=0x1000,bytes=8,snapshot_error='not captured')])
            self.assertIsNone(reader.parameter_bytes(unavailable,0x1000,8))
            self.assertEqual(reader.parameter_bytes(None,0x1000,7),b'capture')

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
