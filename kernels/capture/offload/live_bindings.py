#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Bind original residency operands and named host ports from the same capture."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from kernels.capture.image.metadata import producer_commit,read_json
from kernels.capture.image.initializers import live_roles
from kernels.capture.offload.prefill_state import OriginalPrograms

KERNEL="_ZN6strata7kernels27doorbell_publish_res_kernelEPKfPKiS4_iiiPfPiPj"
PARAMETERS=((0,0,8),(1,8,8),(2,16,8),(3,24,4),(4,28,4),(5,32,4),(6,40,8),(7,48,8),(8,56,8))

def residency(model,roles,reader):
    """Original Verify uses d_res + layer*n_expert, as the nine-argument ABI."""
    windows=[p for p in reader.programs["programs"] if p["kind"]=="window"]
    if not windows:raise ValueError("No original window Programs")
    shape=None;proof=[]
    for p in windows:
        protocol=p["protocol"]
        if len(protocol)!=28 or protocol[0]!=1 or protocol[4]<=0:
            raise ValueError("Window lacks typed layer geometry")
        layers=protocol[4]
        launches=[v for n,v in reader.launches(p["name"]) if n==KERNEL]
        if tuple(map(tuple,reader.layouts.get(KERNEL,())))!=PARAMETERS:
            raise ValueError("Original residency kernel parameter ABI differs")
        if not launches or any(len(v)!=9 for v in launches):
            raise ValueError("Window lacks complete original residency arguments")
        experts={v[3] for v in launches}
        if len(experts)!=1 or min(experts)<=0:raise ValueError("Ambiguous original Expert count")
        experts=next(iter(experts));roots=sorted({v[2] for v in launches})
        if len(roots)!=layers or roots!=[roots[0]+i*experts*4 for i in range(layers)]:
            raise ValueError("Window does not cover every original residency row")
        current=(roots[0],layers,experts)
        if shape is not None and shape!=current:raise ValueError("Windows use different residency tables")
        shape=current
        for v in launches:
            for name,address,size in (("x",v[6],v[4]*4),("ids",v[7],v[5]*4),("seq",v[8],4)):
                r=roles[name]
                if size<=0 or address<r["va"] or address>r["va"]+r["bytes"] or size>r["va"]+r["bytes"]-address:
                    raise ValueError("Original residency output exceeds named host role: "+name)
        proof.append(dict(program=p["name"],rows=p["rows"],launches=len(launches),residency_rows=layers))
    address,layers,experts=shape;size=layers*experts*4
    matches=[(b,address-a["va"]) for b in model["banks"] for a in b["aliases"]
             if a["va"]<=address and address+size<=a["va"]+a["bytes"]]
    if len(matches)!=1:raise ValueError("Residency table lacks one initialized model view")
    bank,offset=matches[0]
    if not any(a<=offset and offset+size<=b for a,b in bank["initial_spans"]):
        raise ValueError("Residency table lies outside initialized owned bytes")
    return dict(va=address,bytes=size,layers=layers,experts=experts,
                allocation=bank["allocation"],offset=offset),proof

def prepare(executable,programs,banks,controls,data,output):
    model=read_json(Path(data).read_text());output=Path(output)
    reader=OriginalPrograms(executable,programs,banks,controls)
    state=Path(model["source_state"]).resolve()
    for source in (reader.programs,reader.banks):
        if Path(source["source_state"]).resolve()!=state:
            raise ValueError("Live bindings require same-capture Programs and model data")
    if (Path(reader.controls["source_run"]).resolve()!=Path(model["source_run"]).resolve()
        or Path(reader.controls["source_pack"]).resolve()!=Path(model["source_pack"]).resolve()):
        raise ValueError("Live control initialization belongs to another source run")
    aliases=[(i,a["va"],a["bytes"]) for i,b in enumerate(model["banks"]) for a in b["aliases"]]
    host=live_roles(model,aliases)
    r,proof=residency(model,host["roles"],reader)
    result=dict(format="modelos-strata-live-bindings-v1",model=model["model"],
        producer_commit=producer_commit(),source_state=str(state),source_run=model["source_run"],
        source_pack=model["source_pack"],source_object=str(Path(executable).resolve()),
        source_kernel=KERNEL,parameter_layout=PARAMETERS,residency=r,templates=proof,
        host_roles=host["roles"],
        boundary="Original named kernel ABI and all window row operands bound to same-source initialized Tensor "
                 "views and named host ports; metadata only, no residency contents, GPU launch or prefix receipt")
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open("x") as f:f.write(json.dumps(result,indent=2)+"\n")
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("executable","programs","banks","controls","data","output"):p.add_argument("--"+name,required=True)
    a=p.parse_args();r=prepare(a.executable,a.programs,a.banks,a.controls,a.data,a.output)
    print(json.dumps(dict(residency=r["residency"],windows=len(r["templates"]),boundary=r["boundary"])))
if __name__=="__main__":main()
