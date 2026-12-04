# SPDX-License-Identifier: MIT
"""The Image encoder admits complete state only from its own initialized source."""
import copy
import json
from pathlib import Path
import struct
import tempfile
import unittest
from kernels.capture.image.checkpoint import initial,HEADER

def inputs(d):
    source=dict(source_state=str(d/"state.json"),initial="strata-model-initial-20",initial_seq=20)
    (d/"state.json").write_text("{}")
    q=dict(idx_tail=0x30000,idx_dead=0x30180,idx_block_pos=0x30200,idx_pooled=0x31000,max_cells=128,
           k=0x40000,v=0x50000,k_scale=0x60000,v_scale=0x61000,page_table=0x62000,
           kv_heads=1,head_dim=64,page_size=64)
    draft=dict(k=0x70000,v=0x80000,k_scale=0x90000,v_scale=0x91000,page_table=0x92000,
               kv_heads=1,head_dim=64,page_size=64,key_transforms=[])
    profile=dict(gdn_state=0x10000,ple_history=0x20000,
                 qsa=[q],draft_qsa=draft,rope=dict(max_pos=128))
    geometry=dict(layers=2,n=4,hc=1,idx_dim=32,s=2,hv=2,hk=1,zv=4,conv=2)
    running=dict(gdn=0x10000,gdn_layer_bytes=64,ple=0x20000,ple_bytes=144,
        gdn_layers=1,qsa_layers=1,index_width=32,index_block=4,
        qsa=[dict(tail=q["idx_tail"],dead=q["idx_dead"],block_position=q["idx_block_pos"],
                  pooled=q["idx_pooled"],max_cells=128,pooled_rows=34)])
    main=dict(key=q["k"],value=q["v"],key_scale=q["k_scale"],value_scale=q["v_scale"],pooled=q["idx_pooled"],page_table=q["page_table"],
              logical_pages=2,physical_slots=2,page_size=64,kv_heads=1,head_dim=64,
              index_width=32,index_block=4,pooled_rows=34,layer=0,page_map_offset=0,page_map_bytes=8)
    tail=dict(main,key=draft["k"],value=draft["v"],key_scale=draft["k_scale"],value_scale=draft["v_scale"],
              pooled=0,page_table=draft["page_table"],index_width=0,index_block=0,pooled_rows=0,layer=1,page_map_offset=8)
    layout=dict(format="modelos-checkpoint-layout-v2",source_state=source["source_state"],
        initial_checkpoint=source["initial"],initial_seq=20,history_rows=9,hc=1,embedding=4,
        running=running,positional=[main,tail],page_maps="page-maps.bin",page_map_bytes=16,
        source_rotary=profile["rope"],draft_key_transforms=[])
    (d/"layout.json").write_text(json.dumps(layout))
    pages=struct.pack("<4i",1,0,0,1);(d/"page-maps.bin").write_bytes(pages)
    return profile,geometry,source,layout,pages

class CheckpointImage(unittest.TestCase):
    def test_initial_and_full_share_one_wire_and_preserve_observed_maps(self):
        with tempfile.TemporaryDirectory() as t:
            d=Path(t);profile,g,source,layout,pages=inputs(d)
            zero=initial(profile,g,128)
            full=initial(profile,g,128,layout=d/"layout.json",source=source,banks=[(0x10000,4096,[0x20000])])
            self.assertEqual(HEADER.unpack_from(zero)[13],0)
            self.assertEqual(HEADER.unpack_from(zero)[5],64)
            changed=initial(profile,dict(g,s=4,hv=4),128)
            self.assertEqual(HEADER.unpack_from(changed)[5],304)
            header=HEADER.unpack_from(full)
            self.assertEqual((header[3],header[9],header[13],header[15]),(128,1,2,16))
            self.assertEqual(full[header[16]:header[17]],pages)
            self.assertEqual(full[header[17]:],struct.pack('<5Q',0,0,4096,0x10000,0x20000))

    def test_foreign_version_shape_or_original_operand_is_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            d=Path(t);profile,g,source,layout,_=inputs(d)
            for change in ("source","version","shape","pool","table","rope","draft"):
                with self.subTest(change=change):
                    wrong=copy.deepcopy(layout)
                    if change=="source":wrong["source_state"]=str(d/"other.json")
                    elif change=="version":wrong["initial_seq"]=21
                    elif change=="shape":wrong["running"]["gdn_layer_bytes"]+=4
                    elif change=="pool":wrong["positional"][0]["key"]+=4096
                    elif change=="table":wrong["positional"][0]["page_table"]+=4
                    elif change=="rope":wrong["source_rotary"]["max_pos"]+=1
                    else:wrong["draft_key_transforms"]=[dict(kernel="foreign")]
                    (d/"layout.json").write_text(json.dumps(wrong))
                    with self.assertRaises(ValueError):
                        initial(profile,g,128,layout=d/"layout.json",source=source)

if __name__=="__main__":unittest.main()
