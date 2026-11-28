#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Observe the retained native RMS weight transform using original CPU references."""
import argparse
import json
import os
from pathlib import Path
os.environ["CUDA_VISIBLE_DEVICES"]=""
import torch
from safetensors import safe_open
from adapters import TraceAdapters


def difference(a,b):
    error=a.float()-b.float()
    return dict(elements=error.numel(),mismatches=int(torch.count_nonzero(error)),
        max_abs=float(error.abs().max()),rms=float(error.square().mean().sqrt()),finite=bool(torch.isfinite(a).all()))


@torch.no_grad()
def check(binding,model,definitions):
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
    return dict(scope=report["scope"],bound_operations=report["bound_operations"],
        unbound_operations=report["unbound_operations"],program=report["program"],
        weight_source=source,hf_tensor=name,hf_dtype=str(stored.dtype),
        native_vs_stored=difference(native,export_weight),
        native_vs_fp32_effective=difference(native,effective),
        native_vs_bf16_effective=difference(native,effective.to(torch.bfloat16)),
        cpu_trace_output=difference(image_reference,expected),reference_calls=dict(library.calls),
        source_epsilon=1e-6,native_epsilon=report["epsilon"],
        interpretation="Actual Image weight transform and CPU reference precision differences only; no native GPU arithmetic or runtime binding equivalence; no numeric gate")


def main():
    p=argparse.ArgumentParser(__doc__)
    for name in ["binding","model","definitions","output"]:p.add_argument("--"+name,required=True)
    a=p.parse_args();result=check(a.binding,a.model,a.definitions)
    Path(a.output).write_text(json.dumps(result,indent=2)+"\n");print(json.dumps(result))
if __name__=="__main__":main()
