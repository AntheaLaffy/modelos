# SPDX-License-Identifier: MIT
"""Extract the original MTP BF16 calls for the existing native factories."""
import argparse
import json
from pathlib import Path
from models.qwen3_5.capture import fp8_context
from models.qwen3_5.gate import decode_graphs

WEIGHTS={"fc.weight","layers.0.self_attn.qkv_proj.weight","layers.0.self_attn.o_proj.weight",
         "layers.0.mlp.gate_up_proj.weight","layers.0.mlp.down_proj.weight"}


def decode(inventory):
    data,tensors,events=fp8_context(inventory)
    if not tensors.get('complete') or not tensors.get('model','').endswith('.Qwen3_5MultiTokenPredictor'):
        raise ValueError('Original post-load Qwen3.5 MTP tensor storage required')
    snapshots={};graphs={}
    for event in events:
        key=event['pid'],event.get('executable')
        if event['event']=='graph_nodes':snapshots[key]=event
        elif event['event']=='graph_replay' and event['phase'].startswith('production-'):
            graphs[key]=snapshots[key]
    raw,report=decode_graphs(inventory,data,tensors,graphs.values(),WEIGHTS)
    found={name for case in report['cases'] for name in case['weight_names']}
    if found!=WEIGHTS:raise ValueError('Missing actual replayed MTP projections: '+str(WEIGHTS-found))
    report['format']='modelos-qwen35-mtp-linears-v1'
    report['tensor_manifest_model']=tensors['model']
    report['boundary']='Original replayed MTP projection calls joined to post-load weight VAs and ELF ABI. Native factory parameter qualification only; attention, MTP state, accepted tokens and end-to-end native inference remain to integrate.'
    return raw,report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('inventory',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    raw,report=decode(a.inventory)
    with a.output.open('xb')as f:f.write(raw)
    with a.output.with_suffix('.json').open('x')as f:json.dump(report,f,indent=2)
    print(json.dumps(dict(cases=len(report['cases']),bytes=len(raw),boundary=report['boundary'])))

if __name__=='__main__':main()
