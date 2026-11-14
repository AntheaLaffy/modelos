#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Select one complete checkpoint layout by original Program operands."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.offload.checkpoint_layout import extents

PAIRS = dict(key="k",value="v",key_scale="k_scale",value_scale="v_scale",
             page_table="page_table",kv_heads="kv_heads",head_dim="head_dim",page_size="page_size")

def unique(programs,name):
    rows=[p for p in programs["programs"] if p["name"].rsplit("-",1)[0]==name]
    if len(rows)!=1:
        raise ValueError("One exact source Program is required: "+name)
    return rows[0]

def prepare(atlas_path,prefill_path,output):
    atlas_path,prefill_path,output=Path(atlas_path),Path(prefill_path),Path(output)
    atlas=json.loads(atlas_path.read_text());profile=json.loads(prefill_path.read_text())
    if atlas["format"]!="modelos-source-q8-atlas-v1":
        raise ValueError("Unsupported source Q8 atlas")
    source_path=Path(atlas["source_state"]).resolve()
    source=json.loads(source_path.read_text())
    programs_path=Path(profile["source"]["qmds"])/"image.json"
    programs=json.loads(programs_path.read_text())
    if Path(programs["source_state"]).resolve()!=source_path:
        raise ValueError("Running and positional descriptors come from different captures")
    window=unique(programs,profile["source"]["program"])
    draft=unique(programs,profile["draft_qsa"]["source_program"])
    w,h=window["protocol"],draft["protocol"]
    if (window["kind"]!="window" or len(w)!=28 or w[0]!=1 or w[3]!=0 or
        draft["kind"] not in ("mtp-draft","mtp-prefill") or len(h)!=40 or h[0]!=1 or
        h[19]<=0 or h[20]<=0):
        raise ValueError("Source Programs lack whole-model checkpoint geometry")
    checkpoint=next(c for c in source["checkpoints"] if c["label"]==atlas["checkpoint"])
    if checkpoint["seq"]!=atlas["checkpoint_seq"]:
        raise ValueError("Changed source checkpoint identity")
    maps=(atlas_path.parent/atlas["page_maps"]).read_bytes()
    if len(maps)!=atlas["page_map_bytes"]:
        raise ValueError("Changed initial page-map payload")
    candidates={q["key"]:q for q in atlas["states"]}
    running_qsa,positional,selected,pages=[],[],[],bytearray()

    def bind(expected,layer,is_draft=False):
        q=candidates.get(expected["k"])
        if q is None or any(q[name]!=expected[field] for name,field in PAIRS.items()):
            raise ValueError("Source Q8 observation differs from Program operands")
        if q["mode"]!=0:
            raise ValueError("Canonical checkpoint needs resident source pools; host-stream map state is not represented")
        at,size=q["page_map_offset"],q["page_map_bytes"]
        if size!=q["logical_pages"]*4 or at<0 or at>len(maps)-size or at%4:
            raise ValueError("Invalid source page-map extent")
        offset=len(pages);pages.extend(maps[at:at+size])
        item={name:q[name] for name in ("key","value","key_scale","value_scale","pooled",
            "logical_pages","physical_slots","page_size","kv_heads","head_dim","page_table",
            "index_width","index_block","pooled_rows")}
        item.update(layer=layer,page_map_offset=offset,page_map_bytes=size)
        if is_draft:
            # The draft forward has no indexer. Its allocated spare index
            # buffers are not semantic draft state in the original Program.
            item.update(pooled=0,index_width=0,index_block=0,pooled_rows=0)
        else:
            for field,observed in (("idx_tail","tail"),("idx_dead","dead"),("idx_pooled","pooled"),
                                   ("idx_block_pos","block_position"),("max_cells","max_cells")):
                if expected[field]!=q[observed]:
                    raise ValueError("QSA running state is paired with the wrong positional pool")
            running_qsa.append({name:q[field] for name,field in (
                ("tail","tail"),("dead","dead"),("block_position","block_position"),
                ("pooled","pooled"),("max_cells","max_cells"),("pooled_rows","pooled_rows"))})
        positional.append(item)
        selected.append(dict(layer=layer,owner=q["owner"],observed_seq=q["observed_seq"],
                             rotated=q["rotated"],scale_group=q["scale_group"]))
        return q

    if not profile["qsa"]:
        raise ValueError("Source window has no QSA state")
    main=[bind(q,i) for i,q in enumerate(profile["qsa"])]
    draft_q=bind(profile["draft_qsa"],len(main),True)
    if h[22]!=draft_q["max_cells"]:
        raise ValueError("Draft protocol capacity differs from its observed pool")
    if any((q["index_width"],q["index_block"])!=(main[0]["index_width"],main[0]["index_block"]) for q in main):
        raise ValueError("Source QSA index geometry differs between layers")
    gdn_layers=w[4]-len(main)
    if (gdn_layers<=0 or profile["gdn_layer_floats"]<=0 or
        not profile["gdn_state"]<=profile["gdn_conv"]<profile["gdn_state"]+profile["gdn_layer_floats"]*4):
        raise ValueError("Source window lacks GDN geometry")
    shape=dict(gdn=profile["gdn_state"],gdn_layer_bytes=profile["gdn_layer_floats"]*4,
               gdn_layers=gdn_layers,ple=profile["ple_history"],ple_bytes=9*h[19]*h[20]*4,
               qsa_layers=len(main),index_width=main[0]["index_width"],
               index_block=main[0]["index_block"],qsa=running_qsa)
    # NG_HIST=9 is the original pinned history_advance/conversation-state ABI,
    # combined with the actually observed HC/embedding dimensions above.
    running_regions=dict(gdn=extents(checkpoint["gpu_mappings"],shape["gdn"],
                                     shape["gdn_layer_bytes"]*gdn_layers),
                         ple=extents(checkpoint["gpu_mappings"],shape["ple"],shape["ple_bytes"]))
    if any(r["unmapped"] for r in running_regions.values()):
        raise ValueError("Source running state has an unmapped interval")
    result=dict(format="modelos-checkpoint-layout-v2",source_state=str(source_path),
        source_atlas=str(atlas_path.resolve()),source_profile=str(prefill_path.resolve()),
        source_programs=str(programs_path.resolve()),window=window["name"],draft=draft["name"],
        initial_checkpoint=atlas["checkpoint"],initial_seq=atlas["checkpoint_seq"],
        history_rows=9,hc=h[19],embedding=h[20],
        running=shape,running_regions=running_regions,positional=positional,selected=selected,
        page_maps="page-maps.bin",page_map_bytes=len(pages),
        draft_key_transforms=profile["draft_qsa"]["key_transforms"],
        source_rotary=profile["rope"],
        boundary="One same-capture running/main/draft layout and actual INITIAL page maps; "
                 "no committed version, transfer fence, cache receipt or native output qualification")
    output.mkdir(parents=True,exist_ok=False)
    (output/"page-maps.bin").write_bytes(pages)
    (output/"image.json").write_text(json.dumps(result,indent=2)+"\n")
    return result

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas",type=Path,required=True)
    parser.add_argument("--prefill",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    a=parser.parse_args();result=prepare(a.atlas,a.prefill,a.output)
    print(json.dumps(dict(main=result["running"]["qsa_layers"],draft=1,
                          page_map_bytes=result["page_map_bytes"],boundary=result["boundary"])))

if __name__=="__main__":
    main()
