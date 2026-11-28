#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay a norm cone from production-composed MOSARC01 buffer bindings on CPU."""
import argparse
import copy
import json
import operator
import os
from pathlib import Path
os.environ["CUDA_VISIBLE_DEVICES"]=""
import torch
from canonical import TraceCanonicalizer, cpu_reference, original_causal_mask


def dtype(name):
    return getattr(torch,name.removeprefix("torch."))


def multi_context(bundle_path,definitions,selection):
    bp=Path(bundle_path);bundle=json.loads(bp.read_text())
    def load(name):
        return torch.export.load((bp.parent/bundle["exports"][name]["nodes"]).with_suffix(".pt2"))
    canonical=TraceCanonicalizer(load("final_norm"),definitions,bundle["config"])
    fragment="full_attention" if selection.startswith("gqa") else "linear_attention"
    ep=load(fragment).run_decompositions({})
    original_nodes={n.name:n for n in copy.deepcopy(ep.graph_module).graph.nodes}
    raw_names={n.name for n in ep.graph.nodes if n.op=="call_function"
        and "torch_chunk_gated_delta_rule" in str(n.meta.get("stack_trace",""))}
    canonical.apply(ep)
    region=canonical.attention_regions[0] if selection.startswith("gqa") else canonical.gdn_regions[0]
    values={}
    for node in region["inputs"]:
        meta=node.meta["val"]
        if not selection.startswith("gqa") and meta.ndim==3:
            value=torch.rand(tuple(meta.shape),dtype=meta.dtype)
            if meta.dtype==torch.float32:value=-value*0.1
        else:value=torch.randn(tuple(meta.shape),dtype=meta.dtype)
        values[node.name]=value
    if selection.startswith("gqa"):
        indices=region["entry"]["indices"]
        q=values[region["inputs"][indices["query"]].name]
        mask=original_causal_mask(bundle["config"],q)
        if selection=="gqa_unmasked":mask=torch.zeros_like(mask)
        values[region["inputs"][indices["mask"]].name]=mask
    expected=cpu_reference(region["original"])(*[values[n.name] for n in region["inputs"]])
    return dict(fragment=fragment,values=values,expected=expected,
        nodes=original_nodes if selection=="raw_gdn" else {n.name:n for n in ep.graph.nodes},
        raw_names=raw_names,target=str(region["replacement"].target),calls=canonical.reference_counts)


@torch.no_grad()
def replay(plan_path,pattern_path,definitions,selection,bundle_path=None):
    torch.set_num_threads(1);torch.manual_seed(20261128)
    plan=json.loads(Path(plan_path).read_text())
    context=None
    if selection not in {"final_norm","h128"}:
        context=multi_context(bundle_path,definitions,selection)
        expected=context["expected"];weight=None;hidden=None
    else:
        ep=torch.export.load(pattern_path)
        TraceCanonicalizer(ep,definitions)  # configure original Trace CPU references
        original=cpu_reference(ep.run_decompositions({}).graph_module)
        placeholders=[n.meta["val"] for n in original.graph.nodes if n.op=="placeholder"]
        weight_meta,hidden_meta=placeholders
        weight=torch.randn(tuple(weight_meta.shape),dtype=weight_meta.dtype)*0.1
        hidden=torch.randn(tuple(hidden_meta.shape),dtype=hidden_meta.dtype)
        expected=original(weight,hidden)[0]
    stages=plan["graph"]["stages"];calls=plan["calls"]
    if len(stages)!=len(calls):
        raise ValueError("replay expects generated one-instance stages")
    selected=[]
    for stage,call in zip(stages,calls):
        if stage["op"]!=call["op"] or stage["first"]!=call["layer"] or stage["every"]!=0:
            raise ValueError("serialized stage order differs from production compose")
        desc=json.loads(call["op"])
        if selection=="final_norm" and desc["source"]["fragment"]=="final_norm":
            selected.append((stage,call,desc))
        elif selection=="h128" and not selected and desc.get("trace_vocabulary",{}).get("definition")=="rmsnorm_h128":
            shape=desc["output_meta"]["shape"]
            if shape==[str(n) for n in hidden.shape]:
                selected.append((stage,call,desc))
        elif context is not None and desc["source"]["fragment"]==context["fragment"]:
            if selection=="raw_gdn" and call["layer"]==0 and desc["source"]["node"] in context["raw_names"]:
                selected.append((stage,call,desc))
            elif selection!="raw_gdn" and not selected and desc["target"]==context["target"]:
                selected.append((stage,call,desc))
    if not selected:
        raise ValueError("no norm cone matches this original pattern")
    arena=torch.empty(plan["arena"]["bytes"],dtype=torch.uint8)
    base=plan["arena"]["base"]
    values={};hidden_address=None;writes=[];last=None;weight_roles=set()
    external={};cut_bindings={}

    def store(resolved,value):
        kind,address,capacity=resolved
        if kind!=0 or not isinstance(value,torch.Tensor):
            raise ValueError("norm replay requires tensor buffer outputs")
        raw=value.contiguous().reshape(-1).view(torch.uint8).reshape(-1).clone()
        offset=address-base
        if offset<0 or raw.numel()>capacity or offset+raw.numel()>arena.numel():
            raise ValueError("binary buffer binding is too small")
        arena.narrow(0,offset,raw.numel()).copy_(raw)
        values[address]=(value.dtype,tuple(value.shape),raw.numel())
        writes.append(dict(address=address,bytes=raw.numel(),capacity=capacity))

    for stage,call,desc in selected:
        if context is not None:
            source=context["nodes"][desc["source"]["node"]]
            def bind(source_value,encoded):
                if isinstance(source_value,torch.fx.Node) and source_value.name in context["values"]:
                    name=source_value.name
                    if name in cut_bindings:return
                    index=encoded["operand"];resolved=call["operands"][index]
                    value=context["values"][name]
                    if resolved[0]==0:store(resolved,value)
                    else:external[(resolved[0],resolved[1])]=value
                    cut_bindings[name]=dict(kind=resolved[0],address=resolved[1],role=stage["operands"][index][1],
                        shape=list(value.shape),dtype=str(value.dtype))
                elif isinstance(source_value,(list,tuple)):
                    for original,item in zip(source_value,encoded):bind(original,item)
                elif isinstance(source_value,dict):
                    for key,item in source_value.items():bind(item,encoded[str(key)])
            bind(source.args,desc["args"]);bind(source.kwargs,desc["kwargs"])
        def decode(value):
            nonlocal hidden_address
            if isinstance(value,list):return [decode(x) for x in value]
            if not isinstance(value,dict):return value
            if "operand" in value:
                index=value["operand"];kind,address,capacity=call["operands"][index]
                role=stage["operands"][index]
                if (kind,address) in external:return external[(kind,address)]
                if kind==1:
                    if context is not None:raise ValueError("unbound external weight cut input")
                    weight_roles.add((call["layer"],role[1]));return weight
                if kind!=0:
                    raise ValueError("norm cone has a non-buffer/non-weight input")
                if address not in values:
                    if context is not None:raise ValueError("unbound binary cut input")
                    if hidden_address is not None:
                        raise ValueError("norm cone has more than one hidden cut input")
                    hidden_address=address;store(call["operands"][index],hidden)
                dt,shape,size=values[address]
                if size>capacity:raise ValueError("buffer capacity changed across a read")
                return arena.narrow(0,address-base,size).view(dt).reshape(shape)
            if "torch_literal" in value:
                literal=value["torch_literal"]
                return dtype(literal) if literal.startswith("torch.") else torch.device("cpu" if literal=="meta" else literal)
            if "slice" in value:return slice(*[decode(x) for x in value["slice"]])
            if "float" in value:return float(value["float"])
            return {k:decode(v) for k,v in value.items()}
        target=desc["target"]
        if target=="<built-in function getitem>":function=operator.getitem
        else:
            namespace,name,overload=target.split(".")
            function=getattr(getattr(getattr(torch.ops,namespace),name),overload)
        result=function(*decode(desc["args"]),**decode(desc["kwargs"]))
        if desc["outputs"] is not None:
            if not isinstance(desc["outputs"],dict) or "operand" not in desc["outputs"]:
                raise ValueError("norm replay expects one tensor result")
            meta=desc["output_meta"]
            if list(result.shape)!=[int(x) for x in meta["shape"]] or result.dtype!=dtype(meta["dtype"]):
                raise ValueError("CPU result differs from the binary tensor descriptor")
            store(call["operands"][desc["outputs"]["operand"]],result)
            address=call["operands"][desc["outputs"]["operand"]][1]
            dt,shape,size=values[address]
            last=arena.narrow(0,address-base,size).view(dt).reshape(shape).clone()
    error=last.float()-expected.float()
    return dict(scope="isolated source cone; production binary buffer layout/compose, packed CPU materialization; symbolic external Places; no native/GPU/whole-model claim",
        selection=selection,cut_bindings=cut_bindings,reference_calls=context["calls"]() if context else None,
        operations=len(selected),buffer_writes=len(writes),distinct_write_addresses=len({x["address"] for x in writes}),
        weight_roles=sorted(weight_roles),hidden_address=hidden_address,
        elements=error.numel(),mismatches=int(torch.count_nonzero(error)),max_abs=float(error.abs().max()),
        rms=float(error.square().mean().sqrt()),finite=bool(torch.isfinite(last).all()),
        numeric_policy="record differences; no tolerance gate")


def main():
    p=argparse.ArgumentParser(__doc__)
    for name in ["plan","pattern","definitions","output"]:p.add_argument("--"+name,required=True)
    p.add_argument("--selection",choices=["final_norm","h128","raw_gdn","gdn","gqa","gqa_unmasked"],required=True)
    p.add_argument("--bundle",help="original Q27 export bundle for GDN/attention cuts")
    args=p.parse_args();result=replay(args.plan,args.pattern,args.definitions,args.selection,args.bundle)
    Path(args.output).write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result))
if __name__=="__main__":main()
