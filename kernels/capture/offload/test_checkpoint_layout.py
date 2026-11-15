# SPDX-License-Identifier: MIT
"""Use the actual retained page reader; a nonidentity page map stays exact."""
import json
from pathlib import Path
import struct
import tempfile
import unittest
from kernels.capture.offload.checkpoint_layout import prepare
from kernels.capture.offload.source_layout import FIELDS

class CheckpointLayout(unittest.TestCase):
    def fixture(self,root,pages=(2,0,1)):
        mapping=0x100000
        q=dict.fromkeys(FIELDS,0)
        q.update(version=1,mode=0,rotated=1,scale_group=64,key=mapping,value=mapping+0x6000,
                 key_scale=mapping+0xc000,value_scale=mapping+0xc300,page_table=mapping+0xd000,
                 logical_pages=3,physical_slots=3,max_cells=130,kv_heads=1,head_dim=128,page_size=64,
                 index_width=32,index_block=4,tail=mapping+0xe000,dead=mapping+0xe180,
                 pooled=mapping+0xf000,block_position=mapping+0xe200,pooled_rows=34,
                 elastic_id=-1,owner=0x8888,seq=10)
        raw=bytearray(8192);struct.pack_into("<3i",raw,4096,*pages)
        (root/"raw.bin").write_bytes(raw)
        indices=[0]*512;indices[13]=4096
        (root/"pages.bin").write_bytes(struct.pack("<512Q",*indices))
        state=dict(raw=str(root/"raw.bin"),q8_layouts=[q],cpu_mappings={
            "1":dict(cpu=0x800000,bytes=2<<20,memory=7)},
            checkpoints=[dict(label="strata-model-initial-20",seq=20,
                coverage=[dict(mapping=1,index=str(root/"pages.bin"))],
                gpu_mappings=[dict(va=mapping,bytes=2<<20,memory=7,offset=0)])])
        path=root/"state.json";path.write_text(json.dumps(state))
        return path,state

    def test_actual_source_pages_and_declared_geometry(self):
        with tempfile.TemporaryDirectory(prefix="modelos-q8-atlas-") as temporary:
            root=Path(temporary);path,state=self.fixture(root)
            result=prepare(path,root/"atlas")
            q=result["states"][0]
            self.assertEqual((root/"atlas/page-maps.bin").read_bytes(),struct.pack("<3i",2,0,1))
            self.assertEqual(q["regions"]["key"]["bytes"],3*64*128)
            self.assertEqual(q["regions"]["key_scale"]["bytes"],3*64*2*2)
            self.assertEqual(q["physical_slots"],3)
            self.assertEqual(q["regions"]["pooled"]["bytes"],34*32*4)
            self.assertEqual(q["page_map_bytes"],12)
            # Existing evidence is not truncated on a repeat.
            with self.assertRaises(FileExistsError):prepare(path,root/"atlas")

    def test_invalid_map_and_missing_backing_fail_before_output(self):
        with tempfile.TemporaryDirectory(prefix="modelos-q8-invalid-") as temporary:
            root=Path(temporary);path,state=self.fixture(root,(3,0,1))
            with self.assertRaises(ValueError):prepare(path,root/"invalid")
            self.assertFalse((root/"invalid").exists())
            path,state=self.fixture(root)
            state["q8_layouts"][0]["value"]=0x900000
            path.write_text(json.dumps(state))
            with self.assertRaises(ValueError):prepare(path,root/"unmapped")
            self.assertFalse((root/"unmapped").exists())
            path,state=self.fixture(root)
            state["gaps"]={"observation_error_61":1}
            path.write_text(json.dumps(state))
            with self.assertRaises(ValueError):prepare(path,root/"gaps")
            self.assertFalse((root/"gaps").exists())

    def test_later_layout_cannot_change_an_earlier_checkpoint(self):
        with tempfile.TemporaryDirectory(prefix="modelos-q8-version-") as temporary:
            root=Path(temporary);path,state=self.fixture(root)
            state["q8_layouts"].append(dict(state["q8_layouts"][0],seq=21,physical_slots=1))
            path.write_text(json.dumps(state))
            result=prepare(path,root/"atlas")
            self.assertEqual(result["states"][0]["physical_slots"],3)
            self.assertEqual(result["states"][0]["observed_seq"],10)

if __name__ == "__main__":
    unittest.main()
