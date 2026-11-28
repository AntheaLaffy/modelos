#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Export library models and independently lower FX tensor dataflow to MOSARC01."""
import argparse
import collections
import json
import os
from pathlib import Path
import struct

def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, default=str) + "\n")

def export_module(module, args, path, kwargs=None, draft=False):
    import torch
    # An unlifted ExportedProgram is already captured in its inference mode
    # and rejects recursive train()/eval(). Set parent inference mode before
    # composing such a child, then leave the captured child unchanged.
    if module.training:
        module.eval()
    exporter = torch.export.draft_export if draft else torch.export.export
    ep = exporter(module, args, kwargs=kwargs, strict=False)
    if draft:
        save(path.with_suffix(".draft.json"),dict(sound_export=ep._report.successful(),
            report=str(ep._report),range_constraints={str(k):str(v) for k,v in ep.range_constraints.items()}))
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

def export_generation_head(cfg, sequence, keep, out, family):
    """Copy the generation suffix from the original library CausalLM export."""
    import copy
    import torch
    if family=="q27":
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM as CausalLM
    elif family=="flash":
        from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM as CausalLM
    else:raise ValueError("unknown CausalLM family: "+family)
    config=copy.deepcopy(cfg)
    config.num_hidden_layers=1
    config.layer_types=config.layer_types[:1]
    with torch.device("meta"):
        model=CausalLM(config).to(torch.bfloat16).eval()
        ids=torch.empty((1,sequence),dtype=torch.int64)
    kwargs=dict(use_cache=False,logits_to_keep=keep,return_dict=False)
    ep=export_module(model,(ids,),out/"original-causal-lm-generation",kwargs)
    module=ep.module();nodes=list(module.graph.nodes)
    head=next(n for n in reversed(nodes) if str(n.target)=="aten.linear.default")
    boundary=head.args[0]
    while str(boundary.target)=="aten.slice.Tensor":
        boundary=boundary.args[0]
    needed=set()
    def visit(node):
        if node is boundary or node in needed:return
        needed.add(node)
        for value in node.all_input_nodes:visit(value)
    visit(head)
    graph=torch.fx.Graph()
    hidden=graph.placeholder("hidden_states");hidden.meta=boundary.meta.copy()
    mapping={boundary:hidden}
    for node in nodes:
        if node in needed:mapping[node]=graph.node_copy(node,lambda n:mapping[n])
    graph.output(mapping[head])
    cut=torch.fx.GraphModule(module,graph)
    with torch.device("meta"):
        value=torch.empty((1,sequence,cfg.hidden_size),dtype=torch.bfloat16)
    export_module(cut,(value,),out/"head")
    result=dict(source="original transformers "+type(model).__name__+".forward",kwargs=kwargs,
        export_layers=1,source_boundary=boundary.name,
        original_suffix_nodes=[n.name for n in nodes if n in needed],
        output_shape=list(head.meta["val"].shape),output_dtype=str(head.meta["val"].dtype),
        scope="original library output demand and Torch FX node_copy; no rewritten model/head math")
    save(out/"generation-head-origin.json",result)
    return result

def export_q27(a):
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    import torch
    from transformers import AutoConfig
    from transformers.masking_utils import create_causal_mask
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer,Qwen3_5RMSNorm
    torch.set_num_threads(1)
    cfg=AutoConfig.from_pretrained(a.model,local_files_only=True).text_config
    cfg._attn_implementation="eager"
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    bundle=dict(family="q27",config=cfg.to_dict(),exports={},
        scope=f"BF16 logical prefill; meta, batch1/sequence{a.sequence}, no cache; not quantized/MTP execution")
    for kind in dict.fromkeys(cfg.layer_types):
        index=cfg.layer_types.index(kind)
        with torch.device("meta"):
            layer=Qwen3_5DecoderLayer(cfg,index).to(torch.bfloat16)
            hidden=torch.empty((1,a.sequence,cfg.hidden_size),dtype=torch.bfloat16)
            d=int(cfg.head_dim*cfg.rope_parameters["partial_rotary_factor"])
            positions=tuple(torch.empty((1,a.sequence,d),dtype=torch.bfloat16) for _ in range(2))
            mask=create_causal_mask(config=cfg,inputs_embeds=hidden,attention_mask=None,past_key_values=None) if kind=="full_attention" else None
        export_module(layer,(hidden,positions),out/kind,dict(attention_mask=mask))
        bundle["exports"][kind]=dict(nodes=kind+".json",source_layer=index)
    with torch.device("meta"):
        embedding=torch.nn.Embedding(cfg.vocab_size,cfg.hidden_size).to(torch.bfloat16)
        ids=torch.empty((1,a.sequence),dtype=torch.int64)
        norm=Qwen3_5RMSNorm(cfg.hidden_size,eps=cfg.rms_norm_eps).to(torch.bfloat16)
        head=torch.nn.Linear(cfg.hidden_size,cfg.vocab_size,bias=False).to(torch.bfloat16)
    modules=[("embedding",embedding,(ids,)),("final_norm",norm,(hidden,))]
    if a.logits_to_keep==0:modules.append(("head",head,(hidden,)))
    for name,module,args in modules:
        export_module(module,args,out/name);bundle["exports"][name]=dict(nodes=name+".json")
    if a.logits_to_keep!=0:
        bundle["generation_head"]=export_generation_head(cfg,a.sequence,a.logits_to_keep,out,"q27")
        bundle["exports"]["head"]=dict(nodes="head.json")
        bundle["scope"]+="; original CausalLM logits_to_keep="+str(a.logits_to_keep)
    bundle["input_contracts"]={"attention_mask":"Transformers create_causal_mask; live mask port in the full-attention export"}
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

def export_flash_indexer(a):
    """Use library draft_export on the small original CPU QSA indexer."""
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    import torch
    from transformers import AutoConfig
    from transformers.masking_utils import create_causal_mask
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextQSAIndexer,Qwen4ExpTextRotaryEmbedding
    torch.set_num_threads(1);torch.manual_seed(20261128)
    cfg=AutoConfig.from_pretrained(a.model,local_files_only=True).text_config
    cfg._attn_implementation="eager"
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    index=cfg.layer_types.index("indexed_attention")
    indexer=Qwen4ExpTextQSAIndexer(cfg,index).to(torch.bfloat16).eval()
    hidden=torch.randn(1,a.sequence,cfg.hidden_size,dtype=torch.bfloat16)
    positions=Qwen4ExpTextRotaryEmbedding(cfg)(hidden,torch.arange(a.sequence).view(1,1,-1))
    mask=create_causal_mask(config=cfg,inputs_embeds=hidden,attention_mask=None,past_key_values=None)
    torch.save(dict(hidden=hidden,positions=positions,mask=mask),out/"indexer-inputs.pt")
    ep=export_module(indexer,(hidden,positions,mask,None),out/"indexer",draft=True)
    capture=dict(program="indexer.pt2",inputs="indexer-inputs.pt",config=cfg.to_dict(),
        sequence=a.sequence,source_layer=index,sound_export=ep._report.successful(),
        draft_report="indexer.draft.json",scope="original CPU library indexer with runtime branch guards; random logical weights, no cache or quantization")
    save(out/"capture.json",capture)
    print(json.dumps(dict(output=str(out),sound_export=capture["sound_export"],
        operations=sum(n.op=="call_function" for n in ep.graph.nodes))))


def export_flash(a):
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    import torch
    from transformers import AutoConfig
    from transformers.masking_utils import create_causal_mask
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextDecoderLayer,Qwen4ExpTextGatedResidual,Qwen4ExpTextModel,Qwen4ExpTextRMSNorm
    torch.set_num_threads(1)
    cfg=AutoConfig.from_pretrained(a.model,local_files_only=True).text_config
    cfg._attn_implementation="eager";cfg._experts_implementation="batched_mm"
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    bundle=dict(family="flash",config=cfg.to_dict(),exports={},
        scope=f"BF16 logical prefill; meta,batch1/sequence{a.sequence},no cache,library batched_mm experts; not IQ3_S/MTP execution")
    capture_path=Path(a.qsa_indexer) if getattr(a,"qsa_indexer",None) else None
    if capture_path is not None:
        capture=json.loads((capture_path/"capture.json").read_text())
        bundle["qsa_indexer_capture"]={**capture,
            **{key:os.path.relpath(capture_path/capture[key],out) for key in ["program","inputs","draft_report"]}}
        bundle["scope"]+="; QSA pooling captured with original runtime guards, draft report retained; fixed causal specialization"
    def indexer_module():
        from torch.export.passes import move_to_device_pass
        # The parent is built under torch.device(meta); archive loading needs
        # real CPU storage before the library device-move pass runs.
        with torch.device("cpu"):
            ep=torch.export.load(capture_path/capture["program"])
        return move_to_device_pass(ep,"meta").module()
    specs=[(k,cfg.layer_types.index(k)) for k in dict.fromkeys(cfg.layer_types)]
    specs += [(f"ple_layer_{i-1}",i-1) for i in cfg.ple_layer_ids]
    for name,index in specs:
        with torch.device("meta"):
            layer=Qwen4ExpTextDecoderLayer(cfg,index).to(torch.bfloat16).eval()
            if capture_path is not None and cfg.layer_types[index]=="indexed_attention":
                layer.self_attn.indexer=indexer_module()
            hidden=torch.empty((1,a.sequence,cfg.hidden_size*cfg.hc_count),dtype=torch.bfloat16)
            d=int(cfg.head_dim*cfg.rope_parameters["partial_rotary_factor"])
            positions=tuple(torch.empty((1,a.sequence,d),dtype=torch.bfloat16) for _ in range(2))
            mask=create_causal_mask(config=cfg,inputs_embeds=hidden,attention_mask=None,past_key_values=None)
            ids=torch.empty((1,a.sequence),dtype=torch.int64)
        ep=export_module(layer,(hidden,positions),out/name,dict(attention_mask=mask,ple_input_ids=ids))
        bundle["exports"][name]=dict(nodes=name+".json",source_layer=index,
            range_constraints={str(k):str(v) for k,v in ep.range_constraints.items()})
    with torch.device("meta"):
        mixer=Qwen4ExpTextGatedResidual(cfg,use_combine=False).to(torch.bfloat16)
        head=torch.nn.Linear(cfg.hidden_size,cfg.vocab_size,bias=False).to(torch.bfloat16)
        narrow=torch.empty((1,a.sequence,cfg.hidden_size),dtype=torch.bfloat16)
    modules=[("hc_output",mixer,(hidden,))]
    if a.logits_to_keep==0:modules.append(("head",head,(narrow,)))
    for name,module,args in modules:
        ep=export_module(module,args,out/name)
        bundle["exports"][name]=dict(nodes=name+".json",
            range_constraints={str(k):str(v) for k,v in ep.range_constraints.items()})
    if a.logits_to_keep!=0:
        bundle["generation_head"]=export_generation_head(cfg,a.sequence,a.logits_to_keep,out,"flash")
        bundle["exports"]["head"]=dict(nodes="head.json",range_constraints={})
        bundle["scope"]+="; original CausalLM logits_to_keep="+str(a.logits_to_keep)
    # Capture the original ungrouped indexer norm as a library FX pattern.
    # Its width is selected against original Trace Definitions by the compiler.
    with torch.device("meta"):
        norm=Qwen4ExpTextRMSNorm(cfg.indexer_head_dim,eps=cfg.rms_norm_eps).to(torch.bfloat16)
        sample=torch.empty((1,a.sequence,cfg.indexer_n_heads,cfg.indexer_head_dim),dtype=torch.bfloat16)
    ep=export_module(norm,(sample,),out/"norm_pattern")
    bundle["exports"]["norm_pattern"]=dict(nodes="norm_pattern.json",range_constraints={})
    # Export the original TextModel around one original indexed layer. The
    # independent compiler takes the model's real prelude and its live-outs.
    with torch.device("meta"):
        scaffold=Qwen4ExpTextModel(cfg).to(torch.bfloat16).eval()
        index=cfg.layer_types.index("indexed_attention")
        scaffold.layers=torch.nn.ModuleList([scaffold.layers[index]])
        if capture_path is not None:
            scaffold.layers[0].self_attn.indexer=indexer_module()
    ep=export_module(scaffold,(ids,),out/"scaffold",dict(use_cache=False))
    bundle["exports"]["scaffold"]=dict(nodes="scaffold.json",source_layer=index,
        range_constraints={str(k):str(v) for k,v in ep.range_constraints.items()})
    save(out/"bundle.json",bundle)
    print(json.dumps(dict(output=str(out),exports=list(bundle["exports"]))))

def main():
    p=argparse.ArgumentParser(__doc__);sub=p.add_subparsers(dest="action",required=True)
    q=sub.add_parser("export-q27");q.add_argument("--model",required=True);q.add_argument("--output",required=True);q.add_argument("--sequence",type=int,default=128);q.add_argument("--logits-to-keep",type=int,default=0,help="original CausalLM generation output demand; 0 keeps all rows");q.set_defaults(run=export_q27)
    q=sub.add_parser("definitions");q.add_argument("--output",required=True);q.set_defaults(run=definitions)
    q=sub.add_parser("coverage");q.add_argument("--bundle",required=True);q.add_argument("--definitions",required=True);q.add_argument("--output",required=True);q.set_defaults(run=coverage)
    q=sub.add_parser("export-flash-indexer");q.add_argument("--model",required=True);q.add_argument("--output",required=True);q.add_argument("--sequence",type=int,default=8);q.set_defaults(run=export_flash_indexer)
    q=sub.add_parser("export-flash");q.add_argument("--model",required=True);q.add_argument("--output",required=True);q.add_argument("--sequence",type=int,default=2);q.add_argument("--logits-to-keep",type=int,default=0,help="original CausalLM output demand; 0 retains all rows");q.add_argument("--qsa-indexer",help="directory produced by export-flash-indexer; preserves its original guards");q.set_defaults(run=export_flash)
    from independent import lower
    q=sub.add_parser("lower");q.add_argument("--bundle",required=True);q.add_argument("--definitions",required=True);q.add_argument("--output",required=True);q.set_defaults(run=lower)
    a=p.parse_args();a.run(a)
if __name__=="__main__":main()


