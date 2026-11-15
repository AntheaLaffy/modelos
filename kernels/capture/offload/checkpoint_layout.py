#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Bind observed Q8 capacity and actual initial page maps to source mappings.

This is a source atlas, not a committed checkpoint or a live page-map mirror.
The provider selects main/draft entries by its original Program operands.
No model values, page identities or pool capacities are manufactured here.
"""
import argparse
import json
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from kernels.capture.offload.capture_frames import Checkpoint
from kernels.capture.offload.source_layout import FIELDS, WIRE, decode

LIMIT = 1 << 57

def descriptor(row):
    values = [row[name] if name != "elastic_id" else row[name] & ((1 << 64)-1) for name in FIELDS]
    return decode(WIRE.pack(*values))

def extents(mappings, address, size):
    if address <= 0 or size <= 0 or address >= LIMIT or size > LIMIT-address:
        raise ValueError("Q8 operand exceeds GPU address space")
    end, at = address+size, address
    parts, holes = [], []
    while at < end:
        cover = [m for m in mappings if m["va"] <= at < m["va"]+m["bytes"]]
        if cover:
            m = max(cover, key=lambda m: m["va"]+m["bytes"])
            count = min(end,m["va"]+m["bytes"])-at
            parts.append(dict(va=at,bytes=count,memory=m["memory"],offset=m["offset"]+at-m["va"]))
        else:
            stop = min([end]+[m["va"] for m in mappings if m["va"] > at])
            count = stop-at
            holes.append(dict(va=at,bytes=count))
        at += count
    return dict(address=address,bytes=size,mappings=parts,unmapped=holes)

def read_gpu(checkpoint, source):
    if source["unmapped"]:
        raise ValueError("Source page table has an unmapped interval")
    return b"".join(checkpoint.read(p["memory"],p["offset"],p["bytes"]) for p in source["mappings"])

def prepare(state_path, output, checkpoint=None):
    state_path, output = Path(state_path), Path(output)
    state = json.loads(state_path.read_text())
    if state.get("gaps"):
        raise ValueError("Source checkpoint has observation gaps")
    candidates = [c for c in state["checkpoints"] if
                  c["label"] == checkpoint] if checkpoint else [
                      c for c in state["checkpoints"] if c["label"].startswith("strata-model-initial")]
    if len(candidates) != 1:
        raise ValueError("One exact source initialization checkpoint is required")
    selected = candidates[0]
    # Reinitialization may reuse a pool. Only the latest descriptor before this
    # checkpoint can describe it; later observations are never read backwards.
    observed = {}
    for row in state.get("q8_layouts",[]):
        if row["seq"] <= selected["seq"]:
            previous = observed.get(row["key"])
            if previous is None or previous["seq"] < row["seq"]:
                observed[row["key"]] = row
    if not observed:
        raise ValueError("Source checkpoint lacks observed Q8 layout descriptors")
    rows, page_maps = [], bytearray()
    with Checkpoint(state,selected["label"]) as cp:
        for source in sorted(observed.values(),key=lambda q:q["seq"]):
            q = descriptor(source)
            cells = q["physical_slots"]*q["page_size"]*q["kv_heads"]
            counts = dict(key=cells*q["head_dim"],value=cells*q["head_dim"],
                          key_scale=cells*(q["head_dim"]//q["scale_group"])*2,
                          value_scale=cells*(q["head_dim"]//q["scale_group"])*2,
                          page_table=q["logical_pages"]*4,
                          tail=(q["index_block"]-1)*q["index_width"]*4,
                          dead=q["index_width"]*4,pooled=q["pooled_rows"]*q["index_width"]*4,
                          block_position=4)
            regions = {name:extents(selected["gpu_mappings"],q[name],size) for name,size in counts.items()}
            # Non-elastic pools have concrete source backing throughout their
            # declared capacity. An elastic pool retains explicit holes, for
            # the actual fault/mapping owner; never fill them with invented data.
            for name, region in regions.items():
                if region["unmapped"] and (q["elastic_id"] < 0 or
                        name not in ("key","value","key_scale","value_scale")):
                    raise ValueError("Unmapped source Q8 operand: "+name)
            raw = read_gpu(cp,regions["page_table"])
            pages = struct.unpack("<%di"%q["logical_pages"],raw)
            if any(p < -1 or p >= q["physical_slots"] for p in pages):
                raise ValueError("Source Q8 page map exceeds observed physical slots")
            if q["mode"] != 1 and any(p < 0 for p in pages):
                raise ValueError("Resident/ring source Q8 page map has a missing page")
            at = len(page_maps)
            page_maps.extend(raw)
            rows.append(dict(owner=source["owner"],observed_seq=source["seq"],**q,
                             regions=regions,page_map_offset=at,page_map_bytes=len(raw)))
    result = dict(format="modelos-source-q8-atlas-v1",source_state=str(state_path.resolve()),
        checkpoint=selected["label"],checkpoint_seq=selected["seq"],page_maps="page-maps.bin",
        page_map_bytes=len(page_maps),states=rows,
        boundary="Observed source Q8 geometry, concrete mapping extents and exact INITIAL page tables; "
                 "no committed position, current residency, payload snapshot, prefix hit or native serving claim")
    output.mkdir(parents=True,exist_ok=False)
    (output/result["page_maps"]).write_bytes(page_maps)
    (output/"image.json").write_text(json.dumps(result,indent=2)+"\n")
    return result

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--checkpoint")
    args = parser.parse_args()
    result = prepare(args.state,args.output,args.checkpoint)
    print(json.dumps(dict(states=len(result["states"]),page_map_bytes=result["page_map_bytes"],
                          boundary=result["boundary"])))

if __name__ == "__main__":
    main()
