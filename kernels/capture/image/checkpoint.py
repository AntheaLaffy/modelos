# SPDX-License-Identifier: MIT
"""Encode the Memory checkpoint schema; every value comes from admitted metadata."""
import struct
from pathlib import Path
from kernels.capture.image.metadata import read_json
from models.flash.state import gdn_layout
HEADER=struct.Struct("<8sII5Q10I")
QSA=struct.Struct("<4Q2I")
Q8=struct.Struct("<5Q10IQ")

def encode(layout,page_maps,context,*,storage=(0,0),banks=()):
    running=layout["running"];qsa=running["qsa"];positional=layout.get("positional",[])
    if (context<=0 or len(qsa)!=running["qsa_layers"] or
        (positional and len(positional) not in (len(qsa),len(qsa)+1))):
        raise ValueError("Checkpoint schema counts differ from running geometry")
    if len(page_maps)!=layout.get("page_map_bytes",0):
        raise ValueError("Checkpoint schema page-map payload differs")
    qsa_at=HEADER.size
    positional_at=qsa_at+len(qsa)*QSA.size if positional else 0
    maps_at=positional_at+len(positional)*Q8.size if positional else 0
    total=maps_at+len(page_maps) if positional else qsa_at+len(qsa)*QSA.size
    if total>0xffffffff or (not positional and page_maps):
        raise ValueError("Checkpoint schema extent exceeds its wire format")
    out=bytearray(HEADER.pack(b"MOSCKPT1",2,HEADER.size,context,running["gdn"],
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
            q["index_width"],q["index_block"],q["pooled_rows"],q["layer"],q["page_table"])
    out+=page_maps
    out+=struct.pack('<2Q',*storage)
    for base,size,dest in banks:
        out+=struct.pack('<'+'Q'*(len(dest)+2),size,base,*dest)
    return bytes(out)


def initial(state, geometry, context, *, layout=None, source=None, banks=()):
    """Initial running state from original Program operands and GGUF geometry.

    Original conversation_state.cpp uses NG_HIST=9 and four-token index
    blocks. These are model ABI dimensions, independent of allocation sizes.
    No positional cells are valid in the initialized version. A complete
    same-source layout may also carry the original main/draft pool geometry
    and INITIAL page maps. Those are not live-map or checkpoint receipts.
    """
    layers=geometry["layers"]-len(state["qsa"])
    if layers<=0:
        raise ValueError("Invalid original running-state geometry")
    qsa=[dict(tail=q["idx_tail"],dead=q["idx_dead"],block_position=q["idx_block_pos"],
              pooled=q["idx_pooled"],max_cells=q["max_cells"],pooled_rows=q["max_cells"]//4+2)
         for q in state["qsa"]]
    running=dict(gdn=state["gdn_state"],gdn_layer_bytes=gdn_layout(geometry)['layer_bytes'],
                 ple=state["ple_history"],ple_bytes=9*geometry["n"]*geometry["hc"]*4,
                 gdn_layers=layers,qsa_layers=len(qsa),index_width=geometry["idx_dim"],
                 index_block=4,qsa=qsa)
    if layout is None:
        return encode(dict(running=running,page_map_bytes=0),b"",context,banks=banks)
    path=Path(layout);full=read_json(path.read_text())
    if (source is None or full.get("format")!="modelos-checkpoint-layout-v2"
        or Path(full["source_state"]).resolve()!=Path(source["source_state"]).resolve()
        or full["initial_checkpoint"]!=source["initial"] or full["initial_seq"]!=source["initial_seq"]):
        raise ValueError("Checkpoint layout must name the same initialized source version")
    if (full["running"]!=running or full["history_rows"]!=9
        or full["hc"]!=geometry["hc"] or full["embedding"]!=geometry["n"]
        or full["source_rotary"]!=state["rope"]
        or full["draft_key_transforms"]!=state["draft_qsa"]["key_transforms"]):
        raise ValueError("Checkpoint layout differs from original model state")
    if len(full["positional"])!=len(state["qsa"])+1:
        raise ValueError("Checkpoint layout omits main/draft positional state")
    pairs=dict(key="k",value="v",key_scale="k_scale",value_scale="v_scale",page_table="page_table",
               kv_heads="kv_heads",head_dim="head_dim",page_size="page_size")
    for q,original in zip(full["positional"],[*state["qsa"],state["draft_qsa"]]):
        if any(q[name]!=original[field] for name,field in pairs.items()):
            raise ValueError("Checkpoint positional operands differ from original Program")
    pages=(path.parent/full["page_maps"]).read_bytes()
    return encode(full,pages,context,banks=banks)


def native(weights, live, context):
    """Declare fresh pools in the same checkpoint wire as captured Programs.

    Device addresses are offsets in the owner-placed KV range. The high bit
    marks offsets in its metadata range; the binder relocates both once.
    """
    from models.flash.weights import GEOMETRY
    at=struct.unpack_from('<I',weights,48)[0]
    g=dict(zip((key for key,_ in GEOMETRY),struct.unpack_from('<20I',weights,at)))
    banks=struct.unpack_from('<I',live,720)[0]
    extension=struct.unpack_from('<I',live,744)[0]
    block,page=struct.unpack_from('<Q8xQ',live,32+6*8)
    flags=struct.unpack_from('<I',weights,44)[0]
    draft=bool(flags&4 and struct.unpack_from('<Q',live,extension+16)[0])
    if block<2 or page==0 or g['attention_interval']<2 or g['head_dim']==0 or g['head_dim']%64:
        raise ValueError('Unsupported Flash state hardware geometry')
    qsa_layers=g['layers']//g['attention_interval'];gdn_layers=g['layers']-qsa_layers
    if not qsa_layers or not gdn_layers:raise ValueError('Unsupported Flash recurrence geometry')
    pages=(context+page-1)//page;cells=pages*page;pooled=context//block+2
    bank=0
    def append(size,alignment=256):
        nonlocal bank
        bank=(bank+alignment-1)&-alignment;offset=bank;bank+=size
        return offset
    layer_bytes=gdn_layout(g)['layer_bytes']
    gdn=append(layer_bytes*gdn_layers,4);ple=append(9*g['n']*g['hc']*4)
    qsa=[];positional=[];maps=bytearray();metadata=1<<63
    for layer in range(qsa_layers+draft):
        main=layer<qsa_layers
        append(0)
        rows=cells*g['kv_heads'];width=g['head_dim']
        fields=[append(size) for size in (rows*width,rows*width,rows*(width//64)*2,rows*(width//64)*2,
            (block-1)*g['idx_dim']*4 if main else 0,g['idx_dim']*4 if main else 0,
            pooled*g['idx_dim']*4 if main else 0,4 if main else 0)]
        append(0)
        if main:qsa.append(dict(tail=fields[4],dead=fields[5],pooled=fields[6],block_position=fields[7],
            max_cells=context,pooled_rows=pooled))
        positional.append(dict(key=fields[0],value=fields[1],key_scale=fields[2],value_scale=fields[3],
            pooled=fields[6] if main else 0,page_map_offset=len(maps),page_map_bytes=pages*4,
            logical_pages=pages,physical_slots=pages,page_size=page,kv_heads=g['kv_heads'],head_dim=width,
            index_width=g['idx_dim'] if main else 0,index_block=block if main else 0,
            pooled_rows=pooled if main else 0,layer=layer,page_table=metadata+len(maps)))
        maps+=struct.pack('<%di'%pages,*range(pages))
    bank=(bank+4095)&-4096;stride=(len(maps)+4095)&-4096
    rows=[(0,bank,[slot*bank for slot in range(1,banks)]),
          (metadata,stride,[metadata+slot*stride for slot in range(1,banks)])]
    return encode(dict(running=dict(gdn=gdn,gdn_layer_bytes=layer_bytes,ple=ple,ple_bytes=9*g['n']*g['hc']*4,
        gdn_layers=gdn_layers,qsa_layers=qsa_layers,index_width=g['idx_dim'],index_block=block,qsa=qsa),
        positional=positional,page_map_bytes=len(maps)),maps,context,storage=(bank,stride),banks=rows)
