# SPDX-License-Identifier: MIT
"""Select witnessed hybrid-model entries for the shared native CUBIN reader.

This produces only a host diagnostic plan. No launch arguments, captured VAs,
CUDA contexts, model payloads or executable Programs enter the plan.
"""
import argparse
import json
from pathlib import Path
from models.qwen3_5.capture import fp8_context,source_graphs,packed


def plan(inventories):
    entries={}
    for inventory,linear in inventories:
        data,_,events=fp8_context(inventory,linear_variants=linear)
        for graph in source_graphs(events,linear_variants=linear):
            for node in graph['nodes']:
                if node['type']!=0:continue # Memory nodes have no CUBIN entry.
                source=next(v for v in data['launches'] if v.get('function')==node['function'] and v['pid']==graph['pid'] and v['name']==node['name'])
                modules=source['module_paths']
                if not modules:raise ValueError('Unresolved original module: '+node['name'])
                # Inventory has already compared entry payloads when equivalent
                # containers exist; keep the chosen container's exact path.
                module=Path(modules[0]).resolve(strict=True)
                params=sorted((p['index'],p['offset'],p['size']) for p in node['parameters'])
                key=(str(module),node['name'])
                row=dict(module=str(module),entry=node['name'],parameter_bytes=len(packed(node['parameters'])),parameters=params,sources=[])
                old=entries.setdefault(key,row)
                if (old['parameters'],old['parameter_bytes'])!=(params,row['parameter_bytes']):raise ValueError('One original entry has inconsistent observed parameter ABI')
                old['sources'].append(dict(inventory=str(Path(inventory).resolve()),phase=graph['phase'],grid=node['grid'],block=node['block'],shared=node['dynamic_shared']))
    return sorted(entries.values(),key=lambda row:(row['module'],row['entry']))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--serving',type=Path,action='append',default=[]);p.add_argument('--linears',type=Path,action='append',default=[])
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    rows=plan([(v,False) for v in a.serving]+[(v,True) for v in a.linears])
    if not rows:raise ValueError('No witnessed model entries')
    text=[]
    for row in rows:
        fields=[row['module'],row['entry'],str(row['parameter_bytes']),';'.join('%d,%d,%d'%tuple(v) for v in row['parameters'])]
        if any('\t' in v or '\n' in v for v in fields):raise ValueError('Unsupported diagnostic plan field')
        text.append('\t'.join(fields)+'\n')
    with a.output.open('x') as f:f.writelines(text)
    report=dict(format='modelos-qwen35-module-inputs-v1',entries=rows,
        boundary='Original serving/linear graph entry resources and declared ABI; host plan for the shared native reader, no module link, GPU or inference qualification')
    with a.output.with_suffix('.json').open('x') as f:json.dump(report,f,indent=2)
    print(json.dumps(dict(entries=len(rows),modules=len({r['module'] for r in rows}),observations=sum(len(r['sources']) for r in rows),boundary=report['boundary'])))


if __name__=='__main__':main()
