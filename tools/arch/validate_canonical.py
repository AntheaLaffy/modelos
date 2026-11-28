#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Check rewritten RMSNorm and GDN source-region ports and CPU dispatch."""
import argparse
import copy
import json
import os
from pathlib import Path
os.environ["CUDA_VISIBLE_DEVICES"]=""
import torch
from canonical import TraceCanonicalizer, cpu_reference, original_causal_mask


def cpu_copy(gm):
    result=copy.deepcopy(gm)
    # The export was captured on meta. Retarget its existing device assertions
    # for this CPU invocation, retaining dtype/layout/shape assertions.
    for node in result.graph.nodes:
        if node.op=="call_function" and node.target==torch.ops.aten._assert_tensor_metadata.default:
            node.update_kwarg("device",torch.device("cpu"))
    result.recompile()
    return result


@torch.no_grad()
def validate(bundle_path,definitions):
    torch.set_num_threads(1);torch.manual_seed(20261128)
    bp=Path(bundle_path);bundle=json.loads(bp.read_text())
    def load(name):
        return torch.export.load((bp.parent/bundle["exports"][name]["nodes"]).with_suffix(".pt2"))
    flash=bundle["family"]=="flash"
    if flash:
        import transformers.models.qwen4_exp.modeling_qwen4_exp
    pattern_name="norm_pattern" if flash and "norm_pattern" in bundle["exports"] else (None if flash else "final_norm")
    canonical=TraceCanonicalizer(load(pattern_name) if pattern_name else None,definitions,bundle["config"])
    pending=[]
    gemms={}
    gemm_count=0
    report=dict(scope="CPU rewritten inference graph and source pattern coverage; no GPU/runtime evidence",matches={})
    names=["linear_attention","ple_layer_1","indexed_attention"] if flash else ["linear_attention","full_attention","final_norm"]
    if pattern_name and pattern_name not in names:
        names.append(pattern_name)
    for name in names:
        ep=load(name).run_decompositions({})
        original=cpu_copy(ep.graph_module) if name==pattern_name else None
        count=canonical.apply(ep)
        for region in canonical.gemm_regions[gemm_count:]:
            gemms.setdefault(region["definition"],region)
        gemm_count=len(canonical.gemm_regions)
        nodes=[n for n in ep.graph.nodes if n.op=="call_function"
               and n.target==torch.ops.modelos_trace.qwen_offset_rmsnorm.default]
        report["matches"][name]=dict(replaced=count,canonical_nodes=len(nodes),
            metadata=[dict(definition=n.meta.get("trace_definition"),shape=list(n.meta["val"].shape),
                dtype=str(n.meta["val"].dtype),modules=str(n.meta.get("nn_module_stack"))) for n in nodes])

        if count["gdn"]:
            pending.append((name,canonical.gdn_regions[-1]))
        if name==pattern_name:
            placeholders=[n for n in original.graph.nodes if n.op=="placeholder"]
            wmeta,xmeta=[n.meta["val"] for n in placeholders]
            x=torch.randn(tuple(xmeta.shape),dtype=xmeta.dtype)
            w=torch.randn(tuple(wmeta.shape),dtype=wmeta.dtype)*0.1
            expected=original(w,x)[0]
            actual=cpu_copy(ep.graph_module)(w,x)[0]
            error=actual.float()-expected.float()
            report["rewritten_cpu_result"]=dict(elements=error.numel(),
                mismatches=int(torch.count_nonzero(error)),max_abs=float(error.abs().max()),
                rms=float(error.square().mean().sqrt()),finite=bool(torch.isfinite(actual).all()))
    # Execute after all region registrations, so multiple source fragments
    # must dispatch to their own saved region instead of the last configured one.
    report["gdn_rewritten_cpu_results"]={}
    for name,region in pending:
        values={}
        for node in region["inputs"]:
            meta=node.meta["val"]
            shape=tuple(meta.shape)
            if meta.ndim==3:
                value=torch.rand(shape,dtype=meta.dtype)
                if meta.dtype==torch.float32:
                    value=-value*0.1
            else:
                value=torch.randn(shape,dtype=meta.dtype)
            values[node.name]=value
        original_core=cpu_reference(region["original"])
        expected=original_core(*[values[n.name] for n in region["inputs"]])
        replacement=region["replacement"]
        actual=replacement.target(replacement.args[0],[values[n.name] for n in replacement.args[1]])
        error=actual.float()-expected.float()
        result=dict(elements=error.numel(),
            mismatches=int(torch.count_nonzero(error)),max_abs=float(error.abs().max()),
            rms=float(error.square().mean().sqrt()),finite=bool(torch.isfinite(actual).all()),
            original_inputs=[n.name for n in region["inputs"]],
            replacement_inputs=[n.name for n in replacement.args[1]],
            ports=region["ports"],source_operations=region["source_operations"],
            reference="original exported library region, not a raw-gate Trace evaluation")
        report["gdn_rewritten_cpu_results"][name]=result
        report["gdn_rewritten_cpu_result"]=result
    report["gemm_rewritten_cpu_results"]={}
    for definition,region in gemms.items():
        inputs=[]
        for node in region["replacement"].args[1:3]:
            meta=node.meta["val"]
            inputs.append(torch.empty_strided(tuple(meta.shape),tuple(meta.stride()),dtype=meta.dtype).normal_())
        expected=region["original"].target(*inputs)
        actual=region["replacement"].target(definition,*inputs,region["replacement"].args[3])
        error=actual.float()-expected.float()
        report["gemm_rewritten_cpu_results"][definition]=dict(elements=error.numel(),
            mismatches=int(torch.count_nonzero(error)),max_abs=float(error.abs().max()),
            rms=float(error.square().mean().sqrt()),finite=bool(torch.isfinite(actual).all()),
            input_shapes=[list(t.shape) for t in inputs],input_strides=[list(t.stride()) for t in inputs],
            source_dtype=str(inputs[0].dtype),base_definition_dtype="float16",reference="original Trace reference")
    report["attention_rewritten_cpu_results"]=[]
    for region in canonical.attention_regions:
        entry=region["entry"];indices=entry["indices"]
        values=[torch.randn(tuple(n.meta["val"].shape),dtype=n.meta["val"].dtype) for n in region["inputs"]]
        query=values[indices["query"]]
        source=cpu_reference(region["original"])
        replacement=region["replacement"]
        cases={"original_causal_mask":original_causal_mask(entry["config"],query),
            "unmasked_input":torch.zeros_like(values[indices["mask"]])}
        results={}
        for name,mask in cases.items():
            values[indices["mask"]]=mask
            expected=source(*values)
            actual=replacement.target(replacement.args[0],values)
            error=actual.float()-expected.float()
            results[name]=dict(elements=error.numel(),mismatches=int(torch.count_nonzero(error)),
                max_abs=float(error.abs().max()),rms=float(error.square().mean().sqrt()),finite=bool(torch.isfinite(actual).all()))
        report["attention_rewritten_cpu_results"].append(dict(results=results,
            source_port_order=[n.name for n in region["inputs"]],indices=indices,scale=entry["scale"]))
    report["attention_unhandled"]=canonical.attention_unhandled
    if bundle.get("qsa_indexer_capture"):
        from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
        from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextQSAIndexer
        capture=bundle["qsa_indexer_capture"]
        ep=torch.export.load(bp.parent/capture["program"])
        fixture=torch.load(bp.parent/capture["inputs"],map_location="cpu",weights_only=True)
        cfg=Qwen4ExpTextConfig(**capture["config"]);cfg._attn_implementation="eager"
        source=Qwen4ExpTextQSAIndexer(cfg,capture["source_layer"]).to(torch.bfloat16).eval()
        source.load_state_dict(ep.state_dict)
        args=(fixture["hidden"],fixture["positions"],fixture["mask"],None)
        expected=source(*args);actual=ep.module()(*args)
        error=actual.float()-expected.float()
        guarded=dict(elements=error.numel(),mismatches=int(torch.count_nonzero(error)),
            max_abs=float(error.abs().max()),finite=bool(torch.isfinite(actual).all()))
        # Observe existing library guards outside the captured visibility
        # partition. This is not a new acceptance threshold or model check.
        changed=(fixture["hidden"],fixture["positions"],torch.zeros_like(fixture["mask"]),None)
        try:
            ep.module()(*changed)
            changed_result=dict(returned=True)
        except Exception as exc:
            changed_result=dict(returned=False,error_type=type(exc).__name__,error=str(exc))
        report["qsa_guarded_indexer"]=dict(causal_result=guarded,changed_visibility=changed_result,
            sound_export=capture["sound_export"],draft_report=capture["draft_report"],
            operations=sum(n.op=="call_function" for n in ep.graph.nodes),
            topk_nodes=sum(n.op=="call_function" and n.target==torch.ops.aten.topk.default for n in ep.graph.nodes),
            runtime_assertions=sum(n.op=="call_function" and n.target==torch.ops.aten._assert_scalar.default for n in ep.graph.nodes),
            scope="original CPU indexer captured at B1/T8, complete blocks/tail, below real2048-token budget; not arbitrary-mask or native/GPU equivalence")
    report["reference_calls"]=canonical.reference_counts()
    report["gdn_unhandled"]=canonical.gdn_unhandled
    report["interpretation"]="Pattern coverage and numeric differences are recorded; no numeric acceptance threshold."
    return report


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument("--bundle",required=True)
    p.add_argument("--definitions",required=True);p.add_argument("--output",required=True)
    a=p.parse_args();r=validate(a.bundle,a.definitions)
    Path(a.output).write_text(json.dumps(r,indent=2,default=str)+"\n")
    print(json.dumps(r,default=str))
if __name__=="__main__":main()
