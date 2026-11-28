#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Export library models, inspect Trace Definitions, generate native MOSARC01."""
import argparse
import collections
import json
import os
from pathlib import Path
import struct

def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, default=str) + "\n")

def export_module(module, args, path, kwargs=None):
    import torch
    ep = torch.export.export(module.eval(), args, kwargs=kwargs, strict=False)
    torch.export.save(ep, path.with_suffix(".pt2"))
    nodes = []
    for n in ep.graph.nodes:
        v = n.meta.get("val")
        nodes.append(dict(name=n.name, op=n.op, target=str(n.target),
            inputs=[x.name for x in n.all_input_nodes],
            shape=list(v.shape) if isinstance(v, torch.Tensor) else None,
            dtype=str(v.dtype) if isinstance(v, torch.Tensor) else None,
            modules=[dict(path=p, cls=str(c)) for p,c in n.meta.get("nn_module_stack",{}).values()]))
    save(path.with_suffix(".json"),nodes)
    return ep

def export_q27(a):
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    import torch
    from transformers import AutoConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer,Qwen3_5RMSNorm
    torch.set_num_threads(1)
    cfg=AutoConfig.from_pretrained(a.model,local_files_only=True).text_config
    cfg._attn_implementation="eager"
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    bundle=dict(family="q27",config=cfg.to_dict(),exports={},
        scope="BF16 logical prefill; meta, batch1/sequence2, no cache; not quantized/MTP execution")
    for kind in dict.fromkeys(cfg.layer_types):
        index=cfg.layer_types.index(kind)
        with torch.device("meta"):
            layer=Qwen3_5DecoderLayer(cfg,index).to(torch.bfloat16)
            hidden=torch.empty((1,2,cfg.hidden_size),dtype=torch.bfloat16)
            d=int(cfg.head_dim*cfg.rope_parameters["partial_rotary_factor"])
            positions=tuple(torch.empty((1,2,d),dtype=torch.bfloat16) for _ in range(2))
        export_module(layer,(hidden,positions),out/kind)
        bundle["exports"][kind]=dict(nodes=kind+".json",source_layer=index)
    with torch.device("meta"):
        embedding=torch.nn.Embedding(cfg.vocab_size,cfg.hidden_size).to(torch.bfloat16)
        ids=torch.empty((1,2),dtype=torch.int64)
        norm=Qwen3_5RMSNorm(cfg.hidden_size,eps=cfg.rms_norm_eps).to(torch.bfloat16)
        head=torch.nn.Linear(cfg.hidden_size,cfg.vocab_size,bias=False).to(torch.bfloat16)
    for name,module,args in [("embedding",embedding,(ids,)),("final_norm",norm,(hidden,)),("head",head,(hidden,))]:
        export_module(module,args,out/name);bundle["exports"][name]=dict(nodes=name+".json")
    save(out/"bundle.json",bundle)
    print(json.dumps(dict(output=str(out),exports=list(bundle["exports"]))))

def definitions(a):
    from huggingface_hub import HfApi,hf_hub_download
    paths=[p for p in HfApi().list_repo_files("flashinfer-ai/flashinfer-trace",repo_type="dataset")
        if p.startswith("definitions/") and p.endswith(".json")]
    for p in paths:
        hf_hub_download("flashinfer-ai/flashinfer-trace",p,repo_type="dataset",local_dir=a.output)
    print("downloaded",len(paths),"original Definition JSON files")

def regions(nodes):
    order=[]
    for n in nodes:
        if n["op"]!="call_function":continue
        paths=[m["path"] for m in n["modules"] if m["path"]]
        root=paths[0].split(".")[0] if paths else ""
        if not order or root!=order[-1]:order.append(root)
    return order

def layer_ops(nodes):
    # Backend fusion: feed_forward includes post-attention add/norm and final add.
    mapping=dict(input_layernorm="input_norm",linear_attn="gated_delta",self_attn="attention",
        post_attention_layernorm="feed_forward",mlp="feed_forward")
    ops=[]
    for region in regions(nodes):
        if not region:continue
        op=mapping[region]
        if not ops or op!=ops[-1]:ops.append(op)
    root=[n for n in nodes if n["op"]=="call_function" and not any(m["path"] for m in n["modules"])]
    if len(root)!=2 or any(n["target"]!="aten.add.Tensor" for n in root):
        raise ValueError("unhandled root operations; preserve them before lowering")
    if len(ops)!=3 or ops[0]!="input_norm" or ops[-1]!="feed_forward":
        raise ValueError(f"unhandled regions: {regions(nodes)}")
    return ops

def mosarc(path,facts,buffers,stages):
    names=bytearray();offsets={}
    def name(s):
        if s not in offsets:offsets[s]=len(names);names.extend(s.encode()+b"\0")
        return offsets[s]
    bdata=bytearray()
    for b in buffers:
        bdata.extend(struct.pack("<8I",name(b["name"]),b["element"],*[x for t in b["dims"] for x in t]))
    sdata=bytearray()
    for s in stages:
        args=s["operands"]
        if len(args)>16:raise ValueError("MOSARC01 operand limit")
        words=[name(s["op"]),s["first"],s["last"],s["every"],s["residues"],s["segment"],len(args)]
        words += [x for pair in args for x in pair]+[0]*(32-2*len(args))
        sdata.extend(struct.pack("<39I",*words))
    data=struct.pack("<8s6I",b"MOSARC01",1,len(facts),len(buffers),len(stages),len(names),0)
    data+=struct.pack(f"<{len(facts)}I",*facts)+bdata+sdata+names
    Path(path).write_bytes(data+b"\0"*((-len(data))%4))

def lower_q27(a):
    bp=Path(a.bundle);bundle=json.loads(bp.read_text());cfg=bundle["config"]
    abi=json.loads(Path(a.bindings).read_text())
    for k,f in dict(layers="num_hidden_layers",hidden="hidden_size",intermediate="intermediate_size",
        query_heads="num_attention_heads",kv_heads="num_key_value_heads",head_dim="head_dim",vocab="vocab_size").items():
        if abi["geometry"][k]!=cfg[f]:raise ValueError("export/native geometry differs: "+k)
    # Native buffer/port signatures are backend bindings, not an architecture schedule.
    signatures={}
    for s in abi["stages"]:
        sig=(s["segment"],s["operands"])
        if s["op"] in signatures and signatures[s["op"]]!=sig:raise ValueError("ambiguous ABI "+s["op"])
        signatures[s["op"]]=sig
    seq={}
    for k in dict.fromkeys(cfg["layer_types"]):
        seq[k]=layer_ops(json.loads((bp.parent/bundle["exports"][k]["nodes"]).read_text()))
    for part,op in [("embedding","aten.embedding.default"),("head","aten.linear.default")]:
        nodes=json.loads((bp.parent/bundle["exports"][part]["nodes"]).read_text())
        if op not in [n["target"] for n in nodes]:raise ValueError("missing "+part+" export")
    stages=[]
    def add(op,first,last,every=0,residues=0):
        segment,operands=signatures[op]
        stages.append(dict(op=op,first=first,last=last,every=every,residues=residues,segment=segment,operands=operands))
    add("embedding",0,0);layers=cfg["layer_types"]
    for pos in range(len(next(iter(seq.values())))):
        groups=collections.OrderedDict()
        for i,k in enumerate(layers):groups.setdefault(seq[k][pos],[]).append(i)
        for op,indices in groups.items():
            if len(indices)==len(layers):add(op,0,len(layers)-1,1,1)
            else:
                for first in range(0,len(layers),32):
                    mask=sum(1<<(i-first) for i in indices if first<=i<first+32)
                    if mask:add(op,first,min(first+31,len(layers)-1),32,mask)
    add("final_norm",len(layers)-1,len(layers)-1)
    if a.sample:add("sample",len(layers)-1,len(layers)-1)
    mosarc(a.output,abi["facts"],abi["buffers"],stages)
    save(a.output+".json",dict(origin=str(bp),scope=bundle["scope"],geometry=abi["geometry"],
        bindings=a.bindings,layer_sequences=seq,deployment_suffix=["sample"] if a.sample else [],stages=stages,
        bytes=Path(a.output).stat().st_size))
    print(len(stages),"stages,",Path(a.output).stat().st_size,"bytes")

def coverage(a):
    bp=Path(a.bundle);bundle=json.loads(bp.read_text());cfg=bundle["config"]
    defs=[json.loads(p.read_text()) for p in sorted(Path(a.definitions).glob("definitions/**/*.json"))]
    def candidates(families,axes):
        result=[]
        for d in defs:
            if d["op_type"] not in families:continue
            constants={k:v["value"] for k,v in d["axes"].items() if v["type"]=="const"}
            differences={k:dict(model=v,definition=constants.get(k)) for k,v in axes.items() if constants.get(k)!=v}
            result.append(dict(name=d["name"],axis_differences=differences,
                status="axis_mismatch" if differences else "axes_match_adapter_review_required"))
        return result
    report=dict(definition_count=len(defs),scope=bundle["scope"],exports={},mappings=[],
        limitations=["No candidate is an executable binding solely because its axes match.",
            "Qwen RMSNorm uses 1+weight; FlashInfer needs an effective-weight/rounding adapter.",
            "BF16 logical export does not establish NVFP4/FP8 packing, state mutation, MTP or device equivalence."])
    qk=cfg["linear_num_key_heads"]
    semantic=[
        ("gated_delta_core",["gdn"],dict(num_q_heads=qk,num_k_heads=qk,
            num_v_heads=cfg["linear_num_value_heads"],head_size=cfg["linear_key_head_dim"])),
        ("attention_core",["gqa_ragged","gqa_paged"],dict(num_qo_heads=cfg["num_attention_heads"],
            num_kv_heads=cfg["num_key_value_heads"],head_dim=cfg["head_dim"])),
        ("rotary",["rope"],dict(head_size=cfg["head_dim"],
            rotary_dim=int(cfg["head_dim"]*cfg["rope_parameters"]["partial_rotary_factor"])))]
    if "num_experts" in cfg:
        semantic.append(("routed_experts",["moe"],dict(num_experts=cfg["num_experts"],
            hidden_size=cfg["hidden_size"],intermediate_size=cfg["moe_intermediate_size"],top_k=cfg["num_experts_per_tok"])))
    for operation,families,axes in semantic:
        report["mappings"].append(dict(operation=operation,model_axes=axes,
            definitions=candidates(families,axes),binding="composite subregion; projections/layout/state remain native"))
    for k,e in bundle["exports"].items():
        ns=json.loads((bp.parent/e["nodes"]).read_text());by_name={n["name"]:n for n in ns}
        report["exports"][k]=dict(regions=regions(ns),
            aten_and_custom_ops=dict(collections.Counter(n["target"] for n in ns if n["op"]=="call_function")))
        for n in ns:
            if n["target"]=="aten.linear.default":
                w=by_name[n["inputs"][1]];shape=w["shape"]
                axes=dict(N=shape[0],K=shape[1])
                report["mappings"].append(dict(export=k,node=n["name"],operation=n["target"],
                    model_axes=axes,dtype=w["dtype"],definitions=candidates(["gemm"],axes),
                    binding="linear semantics; transpose/precision/layout adapter review required"))
        norms=collections.OrderedDict()
        for n in ns:
            for m in n["modules"]:
                if m["cls"].endswith("RMSNorm") and n["target"]=="aten.pow.Tensor_Scalar":
                    norms[m["path"]]=by_name[n["inputs"][0]]["shape"][-1]
        for path,width in norms.items():
            report["mappings"].append(dict(export=k,module=path,operation="rmsnorm",
                model_axes=dict(hidden_size=width),definitions=candidates(["rmsnorm"],dict(hidden_size=width)),
                binding="Qwen effective weight = 1+weight; BF16 addition/rounding must be retained"))
    save(a.output,report);print("coverage:",len(defs),"definitions,",len(report["mappings"]),"source mappings")

def main():
    p=argparse.ArgumentParser(__doc__);sub=p.add_subparsers(dest="action",required=True)
    q=sub.add_parser("export-q27");q.add_argument("--model",required=True);q.add_argument("--output",required=True);q.set_defaults(run=export_q27)
    q=sub.add_parser("definitions");q.add_argument("--output",required=True);q.set_defaults(run=definitions)
    q=sub.add_parser("lower-q27");q.add_argument("--bundle",required=True);q.add_argument("--bindings",required=True);q.add_argument("--output",required=True);q.add_argument("--sample",action="store_true");q.set_defaults(run=lower_q27)
    q=sub.add_parser("coverage");q.add_argument("--bundle",required=True);q.add_argument("--definitions",required=True);q.add_argument("--output",required=True);q.set_defaults(run=coverage)
    a=p.parse_args();a.run(a)
if __name__=="__main__":main()
