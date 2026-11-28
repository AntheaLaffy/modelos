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
    # Original library schemas are the op descriptions, not local rewrites.
    report["definitions"]=[{k:d[k] for k in ["name","op_type","description","tags","axes","constraints","inputs","outputs"] if k in d} for d in defs]
    if bundle["family"]=="flash":
        report["unmapped_composites"]=[
            dict(operation="hyper_connection",reason="No HC Definition in this dataset; original grouped norm/mix/injection ABI remains."),
            dict(operation="ple",reason="No hashed n-gram/PLE Definition in this dataset; library PLE is exported as ATen."),
            dict(operation="qsa_indexer",reason="No same QSA pooling/indexer Definition; DeepSeek DSA descriptions are not equivalent."),
            dict(operation="iq3_s_experts",reason="IQ3_S packing is not the dataset's FP4/FP8 MoE ABI.")]
        report["limitations"].append("The sequence2 QSA export covers the tail, not complete-block pooling; sequence8 hits library data-dependent control flow.")
    save(a.output,report);print("coverage:",len(defs),"definitions,",len(report["mappings"]),"source mappings")

def export_flash(a):
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    import torch
    from transformers import AutoConfig
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextDecoderLayer,Qwen4ExpTextGatedResidual
    torch.set_num_threads(1)
    cfg=AutoConfig.from_pretrained(a.model,local_files_only=True).text_config
    cfg._attn_implementation="eager";cfg._experts_implementation="batched_mm"
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    bundle=dict(family="flash",config=cfg.to_dict(),exports={},
        scope=f"BF16 logical prefill; meta,batch1/sequence{a.sequence},no cache,library batched_mm experts; not IQ3_S/MTP execution")
    specs=[(k,cfg.layer_types.index(k)) for k in dict.fromkeys(cfg.layer_types)]
    specs += [(f"ple_layer_{i-1}",i-1) for i in cfg.ple_layer_ids]
    for name,index in specs:
        with torch.device("meta"):
            layer=Qwen4ExpTextDecoderLayer(cfg,index).to(torch.bfloat16)
            hidden=torch.empty((1,a.sequence,cfg.hidden_size*cfg.hc_count),dtype=torch.bfloat16)
            d=int(cfg.head_dim*cfg.rope_parameters["partial_rotary_factor"])
            positions=tuple(torch.empty((1,a.sequence,d),dtype=torch.bfloat16) for _ in range(2))
            mask=torch.zeros((1,1,a.sequence,a.sequence),dtype=torch.bfloat16)
            ids=torch.empty((1,a.sequence),dtype=torch.int64)
        ep=export_module(layer,(hidden,positions),out/name,dict(attention_mask=mask,ple_input_ids=ids))
        bundle["exports"][name]=dict(nodes=name+".json",source_layer=index,
            range_constraints={str(k):str(v) for k,v in ep.range_constraints.items()})
    with torch.device("meta"):
        embedding=torch.nn.Embedding(cfg.vocab_size,cfg.hidden_size).to(torch.bfloat16)
        mixer=Qwen4ExpTextGatedResidual(cfg,use_combine=False).to(torch.bfloat16)
        head=torch.nn.Linear(cfg.hidden_size,cfg.vocab_size,bias=False).to(torch.bfloat16)
        narrow=torch.empty((1,a.sequence,cfg.hidden_size),dtype=torch.bfloat16)
    for name,module,args in [("embedding",embedding,(ids,)),("hc_output",mixer,(hidden,)),("head",head,(narrow,))]:
        ep=export_module(module,args,out/name)
        bundle["exports"][name]=dict(nodes=name+".json",
            range_constraints={str(k):str(v) for k,v in ep.range_constraints.items()})
    save(out/"bundle.json",bundle)
    print(json.dumps(dict(output=str(out),exports=list(bundle["exports"]))))

def flash_layer(nodes):
    order=regions(nodes);ple=bool(order and order[0]=="ple")
    core=order[2:] if ple else order
    expected=["attn_hyper_connection",None,"","mlp_hyper_connection","mlp",""]
    if len(core)!=len(expected) or any(w is not None and x!=w for x,w in zip(core,expected)):
        raise ValueError(f"unhandled Flash regions: {order}")
    mixer={"linear_attn":"gdn","self_attn":"qsa"}[core[1]]
    root=[n for n in nodes if n["op"]=="call_function" and not any(m["path"] for m in n["modules"])]
    counts=collections.Counter(n["target"] for n in root)
    expected={"aten.unsqueeze.default":4,"aten.mul.Tensor":2,"aten.flatten.using_ints":2,"aten.add.Tensor":2+int(ple)}
    if counts!=expected:raise ValueError(f"unhandled Flash stream operations: {counts}")
    paths={m["path"] for n in nodes for m in n["modules"]}
    if not {"mlp.gate","mlp.experts","mlp.shared_expert","mlp.shared_expert_gate"}<=paths:
        raise ValueError("missing router/routed/shared expert or shared gate")
    if mixer=="qsa" and "self_attn.indexer" not in paths:raise ValueError("missing QSA indexer")
    return dict(mixer=mixer,ple=ple,regions=order)

def lower_flash(a):
    bp=Path(a.bundle);bundle=json.loads(bp.read_text());cfg=bundle["config"]
    abi=json.loads(Path(a.bindings).read_text())
    for k,f in dict(layers="num_hidden_layers",hidden="hidden_size",intermediate="moe_intermediate_size",
        query_heads="num_attention_heads",kv_heads="num_key_value_heads",head_dim="head_dim",vocab="vocab_size").items():
        if abi["geometry"][k]!=cfg[f]:raise ValueError("export/native geometry differs: "+k)
    for index,field in [(2,"hc_count"),(3,"hc_lowrank"),(16,"num_experts"),(17,"num_experts_per_tok"),(18,"shared_expert_intermediate_size")]:
        if abi["facts"][index]!=cfg[field]:raise ValueError("export/native geometry differs: "+field)
    def nodes(name):
        return json.loads((bp.parent/bundle["exports"][name]["nodes"]).read_text())
    types={k:flash_layer(nodes(k)) for k in dict.fromkeys(cfg["layer_types"])}
    ple={i-1 for i in cfg["ple_layer_ids"]}
    for i in ple:
        spec=flash_layer(nodes(f"ple_layer_{i}"))
        if not spec["ple"] or spec["mixer"]!=types[cfg["layer_types"][i]]["mixer"]:
            raise ValueError("PLE export differs from its configured layer")
    for part,target in [("embedding","aten.embedding.default"),("head","aten.linear.default")]:
        if target not in [n["target"] for n in nodes(part)]:raise ValueError("missing "+part+" export")
    if "aten.sigmoid.default" not in [n["target"] for n in nodes("hc_output")]:
        raise ValueError("missing final hyper-connection mixer")
    signatures=[]
    for s in abi["stages"]:
        sig={k:s[k] for k in ["op","segment","operands"]}
        if sig not in signatures:signatures.append(sig)
    stages=[]
    def emit(op,indices,constants=None,segment=None):
        selected=[s for s in signatures if s["op"]==op and (segment is None or s["segment"]==segment)
            and all(s["operands"][i]==[5,v] for i,v in (constants or {}).items())]
        if len(selected)!=1:raise ValueError(f"ambiguous or missing native ABI: {op}/{constants}/{segment}")
        indices=sorted(indices)
        if not indices:return
        if indices==list(range(indices[0],indices[-1]+1)):
            ranges=[(indices[0],indices[-1],1,1)] if len(indices)>1 else [(indices[0],indices[0],0,0)]
        else:
            ranges=[]
            for first in range(0,cfg["num_hidden_layers"],32):
                mask=sum(1<<(i-first) for i in indices if first<=i<first+32)
                if mask:ranges.append((first,min(first+31,cfg["num_hidden_layers"]-1),32,mask))
        for first,last,every,residues in ranges:
            stages.append(dict(selected[0],first=first,last=last,every=every,residues=residues))
    layers=set(range(cfg["num_hidden_layers"]));last=max(layers)
    emit("embedding",[0]);emit("ple",ple)
    # Previous combine fuses this norm unless a PLE writer intervenes.
    emit("hc_read",ple|{0},{0:0,1:0});emit("hc_read",layers-ple-{0},{0:0,1:1})
    for mixer in dict.fromkeys(s["mixer"] for s in types.values()):
        emit(mixer,[i for i,k in enumerate(cfg["layer_types"]) if types[k]["mixer"]==mixer])
    emit("hc_write",layers);emit("hc_read",layers,{0:1,1:1})
    # Existing native host boundaries lower independent shared/routed branches.
    for op in ["router","route_readback","expert_input_readback","shared","expert_groups"]:emit(op,layers)
    unnormalized={i for i in layers if i==last or i+1 in ple}
    emit("combine",unnormalized,{8:0});emit("combine",layers-unnormalized,{8:1})
    emit("hc_output",[last]);deployment=[]
    if a.deployment:
        emit("mtp_prompt",[last]);deployment.append("mtp_prompt")
        joins=sorted(s["segment"] for s in signatures if s["op"]=="join")
        if len(joins)!=2:raise ValueError("native JOIN ABI differs")
        emit("join",layers,segment=joins[0]);emit("join_rows",layers);emit("join",layers,segment=joins[1])
        deployment += ["join","join_rows"]
    mosarc(a.output,abi["facts"],abi["buffers"],stages)
    save(a.output+".json",dict(origin=str(bp),scope=bundle["scope"],geometry=abi["geometry"],
        bindings=a.bindings,layer_types=types,ple_layers=sorted(ple),deployment_suffix=deployment,
        native_boundaries=["route_readback","expert_input_readback","expert_groups"],
        stages=stages,bytes=Path(a.output).stat().st_size))
    print(len(stages),"stages,",Path(a.output).stat().st_size,"bytes")

def main():
    p=argparse.ArgumentParser(__doc__);sub=p.add_subparsers(dest="action",required=True)
    q=sub.add_parser("export-q27");q.add_argument("--model",required=True);q.add_argument("--output",required=True);q.set_defaults(run=export_q27)
    q=sub.add_parser("definitions");q.add_argument("--output",required=True);q.set_defaults(run=definitions)
    q=sub.add_parser("lower-q27");q.add_argument("--bundle",required=True);q.add_argument("--bindings",required=True);q.add_argument("--output",required=True);q.add_argument("--sample",action="store_true");q.set_defaults(run=lower_q27)
    q=sub.add_parser("coverage");q.add_argument("--bundle",required=True);q.add_argument("--definitions",required=True);q.add_argument("--output",required=True);q.set_defaults(run=coverage)
    q=sub.add_parser("export-flash");q.add_argument("--model",required=True);q.add_argument("--output",required=True);q.add_argument("--sequence",type=int,default=2);q.set_defaults(run=export_flash)
    q=sub.add_parser("lower-flash");q.add_argument("--bundle",required=True);q.add_argument("--bindings",required=True);q.add_argument("--output",required=True);q.add_argument("--deployment",action="store_true");q.set_defaults(run=lower_flash)
    a=p.parse_args();a.run(a)
if __name__=="__main__":main()
