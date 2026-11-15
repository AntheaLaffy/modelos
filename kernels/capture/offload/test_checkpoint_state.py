# SPDX-License-Identifier: MIT
"""Match state by actual operands; preserve source page maps and draft semantics."""
import json
from pathlib import Path
import struct
import tempfile
import unittest
from kernels.capture.offload.checkpoint_state import prepare
from kernels.capture.offload.source_layout import FIELDS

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


    def owned_fixture(self,d):
        a,p,atlas,profile=self.fixture(d)
        state=json.loads((d/"state.json").read_text());cp=state["checkpoints"][0]
        cp.update(allocations=[],coverage=[])
        raw=bytearray(4096)
        views={};owned=[]
        values=((2,0,1),(1,2,0),(0,2,1))
        for i,m in enumerate(cp["gpu_mappings"],1):
            index=[(1<<64)-1]*512
            if i<=3:
                index[0xd000//4096]=len(raw)
                raw+=struct.pack("<3i",*values[i-1])+bytes(4096-12)
            path=d/f"index-{i}.bin";path.write_bytes(struct.pack("<512Q",*index))
            views[str(i)]=dict(memory=i,cpu=0x10000000+i*0x400000,bytes=m["bytes"])
            cp["coverage"].append(dict(mapping=i,index=str(path)))
            owned.append(dict(address=m["va"],bytes=m["bytes"],host=False))
        (d/"raw.bin").write_bytes(raw)
        state.update(format="modelos-strata-state-v1",raw=str(d/"raw.bin"),cpu_mappings=views,
            model_memory={cp["label"]:owned},tier_maps=[dict(seq=1,layer=0,experts=[])])
        (d/"state.json").write_text(json.dumps(state))
        run=d/"run";run.mkdir();(run/"config.json").write_text(json.dumps(dict(args=["--max-context","130"])))
        manifest=dict(format="modelos-strata-initial-sources-v1",source_state=str(d/"state.json"),
            source_run=str(run),initial=cp["label"],initial_seq=20)
        mp=d/"data.json";mp.write_text(json.dumps(manifest))
        return p,mp,manifest,profile,state

    def test_owned_views_are_bounded_not_fabricated_observations(self):
        from unittest.mock import patch
        from kernels.capture.offload.checkpoint_state import prepare_views
        with tempfile.TemporaryDirectory() as t:
            d=Path(t);p,m,manifest,profile,state=self.owned_fixture(d)
            with patch("kernels.capture.offload.checkpoint_state._model_geometry",return_value=dict(layers=3,hc=2,n=8,idx_dim=32)):
                result=prepare_views(p,m,d/"bounded")
            self.assertEqual(result["capacity_kind"],"bounded-owned-view")
            self.assertIsNone(result["source_atlas"])
            self.assertEqual([q["physical_slots"] for q in result["positional"]],[3,3,3])
            self.assertEqual((d/"bounded/page-maps.bin").read_bytes(),struct.pack("<9i",2,0,1,1,2,0,0,2,1))
            self.assertTrue(all("observed_seq" not in q and "owner" not in q for q in result["selected"]))

    def test_owned_views_reject_bad_source_pte_and_backing(self):
        from unittest.mock import patch
        from kernels.capture.offload.checkpoint_state import prepare_views
        for bad in ("placed","foreign","initial","pte","alias","unowned","context"):
            with self.subTest(bad=bad), tempfile.TemporaryDirectory() as t:
                d=Path(t);p,m,manifest,profile,state=self.owned_fixture(d)
                if bad=="placed":manifest["placed_from"]={"manifest":"sibling.json"}
                elif bad=="foreign":
                    programs_path=Path(profile["source"]["qmds"])/"image.json"
                    programs=json.loads(programs_path.read_text());programs["source_state"]=str(d/"other.json")
                    programs_path.write_text(json.dumps(programs))
                elif bad=="initial":manifest["initial_seq"]=21
                elif bad=="pte":
                    raw=bytearray((d/"raw.bin").read_bytes());struct.pack_into("<i",raw,4096,3);(d/"raw.bin").write_bytes(raw)
                elif bad=="alias":profile["qsa"][0]["v"]=profile["qsa"][0]["k"];p.write_text(json.dumps(profile))
                elif bad=="unowned":
                    state["model_memory"][manifest["initial"]][0]["bytes"]=0x8000
                    (d/"state.json").write_text(json.dumps(state))
                else:(d/"run/config.json").write_text(json.dumps(dict(args=["--max-context","131"])))
                m.write_text(json.dumps(manifest))
                with patch("kernels.capture.offload.checkpoint_state._model_geometry",return_value=dict(layers=3,hc=2,n=8,idx_dim=32)):
                    with self.assertRaises(ValueError):prepare_views(p,m,d/"invalid")
                self.assertFalse((d/"invalid").exists())

if __name__=="__main__":
    unittest.main()
