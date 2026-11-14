# SPDX-License-Identifier: MIT
"""Encode the Memory checkpoint schema; every value comes from admitted metadata."""
import struct
HEADER=struct.Struct("<8sII5Q10I")
QSA=struct.Struct("<4Q2I")
Q8=struct.Struct("<5Q10I")

def encode(layout,page_maps,context):
    running=layout["running"];qsa=running["qsa"];positional=layout.get("positional",[])
    if (context<=0 or len(qsa)!=running["qsa_layers"] or
        (positional and len(positional)!=len(qsa)+1)):
        raise ValueError("Checkpoint schema counts differ from running geometry")
    if len(page_maps)!=layout.get("page_map_bytes",0):
        raise ValueError("Checkpoint schema page-map payload differs")
    qsa_at=HEADER.size
    positional_at=qsa_at+len(qsa)*QSA.size if positional else 0
    maps_at=positional_at+len(positional)*Q8.size if positional else 0
    total=maps_at+len(page_maps) if positional else qsa_at+len(qsa)*QSA.size
    if total>0xffffffff or (not positional and page_maps):
        raise ValueError("Checkpoint schema extent exceeds its wire format")
    out=bytearray(HEADER.pack(b"MOSCKPT1",1,HEADER.size,context,running["gdn"],
        running["gdn_layer_bytes"],running["ple"],running["ple_bytes"],
        running["gdn_layers"],len(qsa),running["index_width"],running["index_block"],
        qsa_at,len(positional),positional_at,len(page_maps),maps_at,total))
    for q in qsa:
        out+=QSA.pack(q["tail"],q["dead"],q["block_position"],q["pooled"],q["max_cells"],q["pooled_rows"])
    for i,q in enumerate(positional):
        at,size=q["page_map_offset"],q["page_map_bytes"]
        if q["layer"]!=i or size!=q["logical_pages"]*4 or at<0 or at%4 or at>len(page_maps)-size:
            raise ValueError("Invalid checkpoint schema page-map view")
        out+=Q8.pack(q["key"],q["value"],q["key_scale"],q["value_scale"],q["pooled"],
            maps_at+at,q["logical_pages"],q["physical_slots"],q["page_size"],q["kv_heads"],q["head_dim"],
            q["index_width"],q["index_block"],q["pooled_rows"],q["layer"])
    out+=page_maps
    return bytes(out)


def initial(state, geometry, context):
    """Initial running state from original Program operands and GGUF geometry.

    Original conversation_state.cpp uses NG_HIST=9 and four-token index
    blocks. These are model ABI dimensions, independent of allocation sizes.
    No positional cells are valid in the initialized version.
    """
    layers=geometry["layers"]-len(state["qsa"])
    if layers<=0 or state["gdn_conv"]<=state["gdn_state"]:
        raise ValueError("Invalid original running-state geometry")
    qsa=[dict(tail=q["idx_tail"],dead=q["idx_dead"],block_position=q["idx_block_pos"],
              pooled=q["idx_pooled"],max_cells=q["max_cells"],pooled_rows=q["max_cells"]//4+2)
         for q in state["qsa"]]
    running=dict(gdn=state["gdn_state"],gdn_layer_bytes=state["gdn_layer_floats"]*4,
                 ple=state["ple_history"],ple_bytes=9*geometry["n"]*geometry["hc"]*4,
                 gdn_layers=layers,qsa_layers=len(qsa),index_width=geometry["idx_dim"],
                 index_block=4,qsa=qsa)
    return encode(dict(running=running,page_map_bytes=0),b"",context)
