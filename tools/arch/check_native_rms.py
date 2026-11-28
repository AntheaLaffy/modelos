#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Observe the retained native RMS weight transform using original CPU references."""
import argparse
from contextlib import ExitStack
import json
import os
import subprocess
from pathlib import Path
os.environ["CUDA_VISIBLE_DEVICES"]=""
import torch
from safetensors import safe_open
from adapters import TraceAdapters


def difference(a,b):
    error=a.float()-b.float()
    return dict(elements=error.numel(),mismatches=int(torch.count_nonzero(error)),
        max_abs=float(error.abs().max()),rms=float(error.square().mean().sqrt()),finite=bool(torch.isfinite(a).all()))


def program_witness(report,tool,output):
    origin=Path(report["origin"])
    job=Path("/workspaces/modelos/jobs")/origin.parts[0]
    inventory=json.loads((job/"kernel-inventory.json").read_text())
    candidates={p for row in inventory["launches"] if row["name"]==report["entry"]
        for p in row.get("module_paths",[]) if Path(p).name==origin.name}
    if len(candidates)!=1:
        raise ValueError("retained entry/module correspondence is ambiguous")
    module=Path(candidates.pop());retained=module.read_bytes();source=report["program_source"]
    with Path(source["image"]).open("rb") as f:
        f.seek(source["offset"]);image=f.read(source["bytes"])
    # Compare actual module bytes, without calculating or recording digests.
    mismatches=sum(x!=y for x,y in zip(image,retained))+abs(len(image)-len(retained))
    decoded=subprocess.run([tool,"-sass",str(module)],check=True,capture_output=True,text=True)
    Path(output).write_text(decoded.stdout)
    # This is the manually reviewed path for this retained module. Preserve
    # the original instruction text; do not classify kernels from a name/FADD.
    pcs=["0140","0920","0a20","0d20","0d50"]
    lines=[line.split(";")[0]+";" for pc in pcs for line in decoded.stdout.splitlines() if "/*"+pc+"*/" in line]
    return dict(entry=report["entry"],origin=report["origin"],module=str(module),
        image_program=source,image_bytes=len(image),retained_bytes=len(retained),byte_mismatches=mismatches,
        sass=str(output),reviewed_weight_path=lines,weight_parameter_offset=16,
        reviewed_semantics="retained program loads BF16 weight, widens to FP32, adds1 before output multiply; not a BF16 precomputed effective weight",
        library_path="flashinfer.norm.gemma_rmsnorm -> rmsnorm_cute(weight_bias=1.0); RMSNormKernel computes (w + Float32(weight_bias))",
        limits="static retained-program/source evidence; no GPU execution or reduction-rounding proof")


def embedding_rows(report,root,index):
    checks=[]
    for binding in report.get("embedding_bindings",[]):
        rows=report["rows"];columns=binding["columns"];source=binding["weight_source"]
        with Path(source["image"]).open("rb") as f:
            f.seek(source["offset"]);raw=f.read(rows*columns*2)
        native=torch.frombuffer(bytearray(raw),dtype=torch.bfloat16).clone().reshape(rows,columns)
        name=binding["hf_tensor"]
        with safe_open(root/index[name],framework="pt",device="cpu") as f:
            tensor=f.get_slice(name);shape=tensor.get_shape();hf=tensor[:rows,:].to(torch.bfloat16)
        ids=torch.arange(rows,dtype=torch.int64).reshape(1,rows)
        expected=torch.nn.functional.embedding(ids,hf)
        actual=torch.nn.functional.embedding(ids,native)
        checks.append(dict(hf_tensor=name,full_shape=shape,sampled_rows=[0,rows],
            sampled_weight_bytes=len(raw),weight_difference=difference(native,hf),
            cpu_embedding_output=difference(actual,expected),source_ids_role=binding["source_ids_role"],
            program=binding["program"],parameter_bytes=len(binding["parameters"]),
            scope="first rows token IDs only; original Torch embedding with sampled native/HF rows; no full-table or GPU numeric proof"))
    return checks


@torch.no_grad()
def check(binding,model,definitions,tool,sass_output):
    torch.set_num_threads(1);torch.manual_seed(20261128)
    report=json.loads(Path(binding).read_text());source=report["weight_source"]
    with Path(source["image"]).open("rb") as f:
        f.seek(source["offset"]);raw=f.read(source["bytes"])
    native=torch.frombuffer(bytearray(raw),dtype=torch.bfloat16).clone()
    root=Path(model);index=json.loads((root/"model.safetensors.index.json").read_text())["weight_map"]
    name="model.language_model.norm.weight"
    with safe_open(root/index[name],framework="pt",device="cpu") as f:stored=f.get_tensor(name)
    export_weight=stored.to(torch.bfloat16)
    effective=export_weight.float()+1.0
    library=TraceAdapters(definitions)
    rows=report["rows"]
    x=torch.randn(rows,report["columns"],dtype=torch.bfloat16)
    expected=library.qwen_offset_rmsnorm(x,export_weight)
    image_reference=library.reference(TraceAdapters.RMS,x.float(),native.float()).to(x.dtype)
    gemma_reference=library.qwen_offset_rmsnorm(x,native)
    witness=program_witness(report,tool,sass_output)
    checks=[]
    shards={index[b["hf_tensor"]] for b in report["bindings"]}
    with ExitStack() as stack:
        handles={shard:stack.enter_context(safe_open(root/shard,framework="pt",device="cpu")) for shard in shards}
        with Path(source["image"]).open("rb") as image_file:
            for binding in report["bindings"]:
                extent=binding["weight_source"];key=binding["hf_tensor"]
                image_file.seek(extent["offset"])
                value=torch.frombuffer(bytearray(image_file.read(extent["bytes"])),dtype=torch.bfloat16).clone()
                hf=handles[index[key]].get_tensor(key).to(torch.bfloat16)
                checks.append(dict(layer=binding["layer"],hf_tensor=key,role=binding["source_weight_role"],
                    image_extent=extent,difference=difference(value,hf)))
    total=sum(c["difference"]["elements"] for c in checks)
    mismatches=sum(c["difference"]["mismatches"] for c in checks)
    return dict(scope=report["scope"],bound_operations=report["bound_operations"],
        unbound_operations=report["unbound_operations"],program=report["program"],
        weight_source=source,hf_tensor=name,hf_dtype=str(stored.dtype),
        weight_summary=dict(bindings=len(checks),unique_hf_tensors=len({c["hf_tensor"] for c in checks}),
            elements=total,mismatches=mismatches,max_abs=max(c["difference"]["max_abs"] for c in checks)),
        weight_checks=checks,embedding_checks=embedding_rows(report,root,index),
        native_vs_stored=difference(native,export_weight),
        native_vs_fp32_effective=difference(native,effective),
        native_vs_bf16_effective=difference(native,effective.to(torch.bfloat16)),
        cpu_plain_weight_hypothesis=difference(image_reference,expected),
        cpu_gemma_weight_bias_1_hypothesis=difference(gemma_reference,expected),
        program_witness=witness,reference_calls=dict(library.calls),
        source_epsilon=1e-6,native_epsilon=report["epsilon"],
        interpretation="Image stores original offset weights; plain-RMS comparison is a mismatched semantic hypothesis. Retained program/source supports FP32 weight_bias=1; CPU Gemma-reference agreement is not a measured GPU result. No numeric gate.")


def main():
    p=argparse.ArgumentParser(__doc__)
    for name in ["binding","model","definitions","output"]:p.add_argument("--"+name,required=True)
    p.add_argument("--cuobjdump",required=True)
    a=p.parse_args();result=check(a.binding,a.model,a.definitions,a.cuobjdump,str(Path(a.output).with_suffix(".sass")))
    Path(a.output).write_text(json.dumps(result,indent=2)+"\n");print(json.dumps({key:value for key,value in result.items() if key not in {"weight_checks","program_witness"}}))
if __name__=="__main__":main()
