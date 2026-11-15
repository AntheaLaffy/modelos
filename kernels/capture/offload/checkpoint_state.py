#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Select one complete checkpoint layout by original Program operands."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from kernels.capture.offload.checkpoint_layout import extents

PAIRS = dict(key="k",value="v",key_scale="k_scale",value_scale="v_scale",
             page_table="page_table",kv_heads="kv_heads",head_dim="head_dim",page_size="page_size")

def unique(programs,name):
    rows=[p for p in programs["programs"] if p["name"].rsplit("-",1)[0]==name]
    if len(rows)!=1:
        raise ValueError("One exact source Program is required: "+name)
    return rows[0]

def _assemble(atlas,maps,atlas_path,prefill_path,output,*,provenance="observed-host"):
    prefill_path,output=Path(prefill_path),Path(output)
    profile=json.loads(prefill_path.read_text())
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
    if len(maps)!=atlas["page_map_bytes"]:
        raise ValueError("Changed initial page-map payload")
    candidates={q["key"]:q for q in atlas["states"]}
    running_qsa,positional,selected,pages=[],[],[],bytearray()

    def bind(expected,layer,is_draft=False):
        q=candidates.get(expected["k"])
        if q is None or any(q[name]!=expected[field] for name,field in PAIRS.items()):
            raise ValueError("Source Q8 observation differs from Program operands")
        if provenance=="observed-host" and q["mode"]!=0:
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
        if provenance=="observed-host":
            selected.append(dict(layer=layer,owner=q["owner"],observed_seq=q["observed_seq"],
                                 rotated=q["rotated"],scale_group=q["scale_group"]))
        else:
            selected.append(dict(layer=layer,capacity_kind=provenance,regions=q["regions"]))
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
        source_atlas=str(atlas_path.resolve()) if atlas_path else None,
        capacity_kind=provenance,source_view=atlas.get("view_manifest"),view_context=atlas.get("view_context"),
        source_profile=str(prefill_path.resolve()),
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

def prepare(atlas_path,prefill_path,output):
    atlas_path=Path(atlas_path);atlas=json.loads(atlas_path.read_text())
    if atlas["format"]!="modelos-source-q8-atlas-v1":
        raise ValueError("Unsupported source Q8 atlas")
    maps=(atlas_path.parent/atlas["page_maps"]).read_bytes()
    return _assemble(atlas,maps,atlas_path,prefill_path,output)


def _model_geometry(manifest):
    # Reuse Models' one GGUF reader and field catalogue, not another geometry
    # decoder or allocation-size heuristic.
    from models.flash.weights import metadata,GEOMETRY
    from kernels.capture.image.ext4 import Ext4
    objects=json.loads(Path(manifest["source_catalog"]).with_suffix(".json").read_text())["objects"]
    files={o["source"]:name[len("source/"):] for name,o in objects.items() if name.startswith("source/")}
    path=files[objects["tensor/blk.0.hc_attn_norm.weight"]["source"]]
    meta=metadata(Ext4(manifest["source_pack"]),path);arch=meta["general.architecture"]
    return {name:int(meta[arch+"."+key]) for name,key in GEOMETRY}

def prepare_views(prefill_path,manifest_path,output):
    """Admit bounded resident views, not an inferred host allocation capacity.

    A view covers only the recorded model context. Every payload/table byte
    must be model-owned and physically disjoint in that source checkpoint;
    actual indexed PTEs must be an injective mapping within the view.
    """
    from kernels.capture.offload.initial_sources import Initial
    from kernels.capture.offload.capture_frames import Checkpoint
    from kernels.capture.offload.checkpoint_layout import read_gpu
    from kernels.capture.image.metadata import source_arguments
    import struct
    prefill_path,manifest_path=Path(prefill_path),Path(manifest_path)
    m=json.loads(manifest_path.read_text());p=json.loads(prefill_path.read_text())
    if m.get("format")!="modelos-strata-initial-sources-v1" or m.get("placed_from"):
        raise ValueError("Bounded views require exact initialized source data, not relocated sibling bytes")
    source_path=Path(m["source_state"]).resolve();state=json.loads(source_path.read_text());initial=Initial(state)
    if (m["initial"],m["initial_seq"])!=(initial.cp["label"],initial.cp["seq"]):
        raise ValueError("Changed initialized view source")
    programs=json.loads((Path(p["source"]["qmds"])/"image.json").read_text())
    if Path(programs["source_state"]).resolve()!=source_path:
        raise ValueError("View Programs and initialized data come from different captures")
    window=unique(programs,p["source"]["program"]);draft=unique(programs,p["draft_qsa"]["source_program"])
    w,h=window["protocol"],draft["protocol"]
    if len(w)!=28 or len(h)!=40:raise ValueError("Missing whole-model view protocol")
    args=source_arguments(m["source_run"])
    if m.get("source_args",args)!=args or args.count("--max-context")!=1:
        raise ValueError("Changed recorded context")
    context=int(args[args.index("--max-context")+1]);g=_model_geometry(m)
    if context<=0 or (g["layers"],g["hc"],g["n"])!=(w[4],h[19],h[20]) or g["idx_dim"]<=0:
        raise ValueError("Program/model view geometry differs")
    used=[];rows=[];pages=bytearray()
    def owned(address,size):
        region=extents(initial.cp["gpu_mappings"],address,size)
        if region["unmapped"]:raise ValueError("Unmapped checkpoint view")
        for part in region["mappings"]:
            mem,lo,n=part["memory"],part["offset"],part["bytes"]
            if mem in initial.experts or not any(a<=lo and lo+n<=b for a,b in initial.owned.get(mem,[])):
                raise ValueError("Checkpoint view is not initialized model-owned state")
            if any(mem==old_mem and lo<hi and old_lo<lo+n for old_mem,old_lo,hi in used):
                raise ValueError("Checkpoint views physically overlap")
            used.append((mem,lo,lo+n))
        return region
    with Checkpoint(state,initial.cp["label"]) as cp:
        for i,original in enumerate([*p["qsa"],p["draft_qsa"]]):
            is_draft=i==len(p["qsa"]);limit=h[22] if is_draft else original["max_cells"]
            if context>limit:raise ValueError("View context exceeds original Program")
            size=original["page_size"]
            if size<=0:raise ValueError("Invalid original page size")
            count=(context+size-1)//size
            if count<=0 or original["head_dim"]%64:
                raise ValueError("Unsupported typed Q8 view")
            q={name:original[field] for name,field in PAIRS.items()}
            q.update(logical_pages=count,physical_slots=count,max_cells=limit,
                pooled=0 if is_draft else original["idx_pooled"],
                index_width=0 if is_draft else g["idx_dim"],index_block=0 if is_draft else 4,
                pooled_rows=0 if is_draft else limit//4+2)
            data=count*size*q["kv_heads"]*q["head_dim"]
            sizes=dict(key=data,value=data,key_scale=data//32,value_scale=data//32,page_table=count*4)
            if not is_draft:
                q.update(tail=original["idx_tail"],dead=original["idx_dead"],block_position=original["idx_block_pos"])
                sizes.update(tail=3*g["idx_dim"]*4,dead=g["idx_dim"]*4,block_position=4,
                    pooled=q["pooled_rows"]*g["idx_dim"]*4)
            regions={name:owned(q[name],n) for name,n in sizes.items()}
            raw=read_gpu(cp,regions["page_table"]);ids=struct.unpack("<%di"%count,raw)
            if any(v<0 or v>=count for v in ids) or len(set(ids))!=count:
                raise ValueError("Source PTEs do not fit an exclusive resident view")
            q.update(page_map_offset=len(pages),page_map_bytes=len(raw),regions=regions)
            pages.extend(raw);rows.append(q)
        layers=w[4]-len(p["qsa"])
        if layers<=0:raise ValueError("Missing running state")
        owned(p["gdn_state"],layers*p["gdn_layer_floats"]*4)
        owned(p["ple_history"],9*h[19]*h[20]*4)
    view=dict(source_state=str(source_path),checkpoint=initial.cp["label"],checkpoint_seq=initial.cp["seq"],
        page_map_bytes=len(pages),states=rows,view_manifest=str(manifest_path.resolve()),view_context=context)
    return _assemble(view,bytes(pages),None,prefill_path,Path(output),provenance="bounded-owned-view")

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    source=parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--atlas",type=Path)
    source.add_argument("--manifest",type=Path,help="same-source initialized data for bounded resident views")
    parser.add_argument("--prefill",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    a=parser.parse_args()
    result=prepare(a.atlas,a.prefill,a.output) if a.atlas else prepare_views(a.prefill,a.manifest,a.output)
    print(json.dumps(dict(main=result["running"]["qsa_layers"],draft=1,
                          page_map_bytes=result["page_map_bytes"],boundary=result["boundary"])))

if __name__=="__main__":
    main()
