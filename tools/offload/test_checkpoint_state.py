# SPDX-License-Identifier: MIT
"""Match state by actual operands; preserve source page maps and draft semantics."""
import json
from pathlib import Path
import struct
import tempfile
import unittest
from tools.offload.checkpoint_state import prepare
from tools.offload.source_layout import FIELDS

class CheckpointState(unittest.TestCase):
    def fixture(self,d):
        regions=[dict(va=base,bytes=2<<20,memory=i,offset=0) for i,base in enumerate(
            (0x100000,0x500000,0x900000,0xd00000),1)]
        checkpoint=dict(label="strata-model-initial-20",seq=20,gpu_mappings=regions)
        state_path=d/"state.json";state_path.write_text(json.dumps(dict(checkpoints=[checkpoint])))
        qsa=[]
        for i,base in enumerate((0x100000,0x500000,0x900000)):
            q=dict.fromkeys(FIELDS,0)
            q.update(version=1,mode=0,rotated=0,scale_group=64,key=base,value=base+0x6000,
                key_scale=base+0xc000,value_scale=base+0xc300,page_table=base+0xd000,
                logical_pages=3,physical_slots=3,max_cells=130,kv_heads=1,head_dim=128,page_size=64,
                index_width=32,index_block=4,tail=base+0xe000,dead=base+0xe180,
                pooled=base+0xf000,block_position=base+0xe200,pooled_rows=34,
                owner=100+i,observed_seq=10+i,elastic_id=-1,page_map_offset=12*i,page_map_bytes=12)
            qsa.append(q)
        maps=struct.pack("<9i",2,0,1,1,2,0,0,2,1)
        (d/"atlas-pages.bin").write_bytes(maps)
        atlas=dict(format="modelos-source-q8-atlas-v1",source_state=str(state_path),
            checkpoint=checkpoint["label"],checkpoint_seq=20,page_maps="atlas-pages.bin",
            page_map_bytes=len(maps),states=[qsa[2],qsa[0],qsa[1]])  # Physical observation order is not layer order.
        atlas_path=d/"atlas.json";atlas_path.write_text(json.dumps(atlas))
        window=[0]*28;window[0]=1;window[1]=6;window[4]=3
        draft=[0]*40;draft[0]=1;draft[1]=1;draft[19]=2;draft[20]=8;draft[22]=130
        program_dir=d/"programs";program_dir.mkdir()
        (program_dir/"image.json").write_text(json.dumps(dict(source_state=str(state_path),programs=[
            dict(name="window-6-100",kind="window",protocol=window),
            dict(name="mtp-draft-1-200",kind="mtp-draft",protocol=draft)])))
        def operands(q):
            return dict(k=q["key"],v=q["value"],k_scale=q["key_scale"],v_scale=q["value_scale"],
                page_table=q["page_table"],kv_heads=q["kv_heads"],head_dim=q["head_dim"],
                page_size=q["page_size"],idx_tail=q["tail"],idx_dead=q["dead"],idx_pooled=q["pooled"],
                idx_block_pos=q["block_position"],max_cells=q["max_cells"])
        profile=dict(source=dict(qmds=str(program_dir),program="window-6"),
            qsa=[operands(qsa[0]),operands(qsa[1])],draft_qsa=dict(operands(qsa[2]),
                source_program="mtp-draft-1",key_transforms=[]),
            gdn_state=0xd00000,gdn_conv=0xd00040,gdn_layer_floats=32,ple_history=0xd10000,rope={})
        profile_path=d/"prefill.json";profile_path.write_text(json.dumps(profile))
        return atlas_path,profile_path,atlas,profile

    def test_operand_selection_and_complete_shape(self):
        with tempfile.TemporaryDirectory(prefix="modelos-checkpoint-bind-") as temporary:
            d=Path(temporary);a,p,atlas,profile=self.fixture(d)
            result=prepare(a,p,d/"bound")
            self.assertEqual(result["running"]["gdn_layers"],1)
            self.assertEqual(result["running"]["qsa_layers"],2)
            self.assertEqual(result["running"]["ple_bytes"],9*2*8*4)
            self.assertEqual([q["key"] for q in result["positional"]],[0x100000,0x500000,0x900000])
            self.assertEqual([q["layer"] for q in result["positional"]],[0,1,2])
            self.assertEqual([q["page_table"] for q in result["positional"]],[0x10d000,0x50d000,0x90d000])
            draft=result["positional"][-1]
            self.assertEqual((draft["pooled"],draft["index_width"],draft["index_block"],draft["pooled_rows"]),(0,0,0,0))
            self.assertEqual((d/"bound/page-maps.bin").read_bytes(),struct.pack("<9i",2,0,1,1,2,0,0,2,1))
            self.assertEqual([q["owner"] for q in result["selected"]],[100,101,102])

    def test_mispaired_running_state_is_rejected(self):
        with tempfile.TemporaryDirectory(prefix="modelos-checkpoint-pair-") as temporary:
            d=Path(temporary);a,p,atlas,profile=self.fixture(d)
            profile["qsa"][0]["idx_tail"]=profile["qsa"][1]["idx_tail"]
            p.write_text(json.dumps(profile))
            with self.assertRaises(ValueError):prepare(a,p,d/"invalid")
            self.assertFalse((d/"invalid").exists())

    def test_cross_capture_and_missing_pool_are_rejected(self):
        with tempfile.TemporaryDirectory(prefix="modelos-checkpoint-source-") as temporary:
            d=Path(temporary);a,p,atlas,profile=self.fixture(d)
            profile["draft_qsa"]["k"]+=512;p.write_text(json.dumps(profile))
            with self.assertRaises(ValueError):prepare(a,p,d/"missing")
            self.assertFalse((d/"missing").exists())
            program_path=Path(profile["source"]["qmds"])/"image.json"
            programs=json.loads(program_path.read_text());programs["source_state"]=str(d/"different-state.json")
            program_path.write_text(json.dumps(programs))
            with self.assertRaises(ValueError):prepare(a,p,d/"different")
            self.assertFalse((d/"different").exists())

if __name__=="__main__":
    unittest.main()
