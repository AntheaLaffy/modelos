#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Retain original last-layer CPU MoE operands/results from fenced windows.

This reads existing captures and the admitted model disk, with no GPU, source
engine execution, output generation, Image copy or replacement math.
"""
import argparse,json,os,struct,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.paths import paths,build_locks
from kernels.capture.offload.capture_frames import Checkpoint
from kernels.capture.offload.initial_sources import Catalog

def cpu(checkpoint,address,bytes_):
    candidates=[(key,address-v['cpu']) for key,v in checkpoint.views.items()
                if key in checkpoint.coverage and v['cpu']<=address and address+bytes_<=v['cpu']+v['bytes']]
    if len(candidates)!=1:raise ValueError('Expected one original CPU view for '+hex(address))
    return checkpoint.read_index(*candidates[0],bytes_)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--live',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args();data=json.loads(a.data.read_text());live=json.loads(a.live.read_text())
    if Path(data['source_state']).resolve()!=Path(live['source_state']).resolve():raise ValueError('Foreign live bindings')
    if a.dry_run:
        print(json.dumps(dict(source_state=data['source_state'],source_pack=data['source_pack'],output=str(a.output),gpu=False,boundary='Original recorded final-layer operands/reference, no math execution')));return
    a.output.mkdir(parents=True,exist_ok=True)
    with build_locks(paths['build']):
        image=json.loads(Path(data['source_state']).read_text());meta=json.loads(Path(data['source_catalog']).with_suffix('.json').read_text())
        catalog=Catalog(data['source_catalog'],data['source_pack'],image['files'])
        cases=[]
        with Path(data['source_pack']).open('rb',buffering=0) as pack:
            for after in [c for c in image['checkpoints'] if c['label'].startswith('strata-window-after')]:
                before=max((c for c in image['checkpoints'] if c['label'].startswith('strata-window-before') and c['seq']<after['seq']),key=lambda c:c['seq'])
                plans=[v for v in image['plan_bindings'] if before['seq']<v['seq']<after['seq']]
                plan=max(plans,key=lambda v:v['seq']);layer=plan['layer'];tokens=plan['tokens'];k=plan['top'];info=plan['info'];width=info[3]
                if len({v['layer'] for v in plans})!=layer+1:raise ValueError('Incomplete original layer sequence')
                tier=max((v for v in image['tier_maps'] if v['layer']==layer and v['seq']<=plan['seq']),key=lambda v:v['seq'])
                shape=tier['shape'];experts=len(tier['experts'])
                if width!=shape[0]:raise ValueError('Foreign Expert geometry')
                target=a.output/after['label'];target.mkdir(exist_ok=True)
                with Checkpoint(image,after['label']) as cp:
                    x=cpu(cp,info[0],tokens*width*4);ids_raw=cpu(cp,info[1],tokens*k*4)
                    expected=cpu(cp,info[2],tokens*k*width*4)
                    weights=cpu(cp,live['host_roles']['w']['va'],tokens*k*4)
                    counts=struct.unpack('<4i',cpu(cp,info[4],16));entries=counts[1]
                    if min(counts[:3])<0 or entries>tokens*k:raise ValueError('Invalid original GPU group counts')
                    gpu_rows=struct.unpack('<'+str(entries)+'i',cpu(cp,info[6],entries*4))
                    gpu_tokens=struct.unpack('<'+str(entries)+'i',cpu(cp,info[7],entries*4))
                    if len(set(gpu_rows))!=entries or any(not 0<=i<tokens*k or t!=i//k for i,t in zip(gpu_rows,gpu_tokens)):
                        raise ValueError('Original GPU plan has duplicate/foreign rows')
                ids=struct.unpack('<'+str(tokens*k)+'I',ids_raw)
                if any(e>=experts for e in ids):raise ValueError('Original router ID outside Expert bank')
                cpu_rows=[i for i in range(tokens*k) if i not in set(gpu_rows)]
                selected=sorted({ids[i] for i in cpu_rows})
                if any(ids[i] in selected for i in gpu_rows):raise ValueError('One original Expert split between CPU/GPU groups')
                blobs=[]
                for expert in selected:
                    blob=bytearray();sources=[]
                    for role in ('gate','up','down'):
                        item=meta['objects'][f'tensor/blk.{layer}.ffn_{role}_exps.weight']
                        if item['shape'][-1]!=experts or item['bytes']%experts or item['dtype']!=shape[2 if role!='down' else 3]:
                            raise ValueError('Source tensor differs from original Expert format')
                        size=item['bytes']//experts;logical=item['logical']+expert*size
                        for lo,physical,n in catalog.parts(logical,size):
                            chunk=os.pread(pack.fileno(),n,physical)
                            if len(chunk)!=n:raise ValueError('Short original Expert read')
                            blob.extend(chunk);sources.append(dict(role=role,logical=lo,physical=physical,bytes=n))
                    if len(blob)!=shape[11]:raise ValueError('Original packed Expert span differs')
                    name=f'expert-{expert}.bin';(target/name).write_bytes(blob);blobs.append(dict(expert=expert,path=name,sources=sources))
                for name,raw in [('input.bin',x),('ids.bin',ids_raw),('weights.bin',weights),('reference.bin',expected)]:
                    (target/name).write_bytes(raw)
                row=dict(before=before['label'],after=after['label'],layer=layer,tokens=tokens,top_k=k,experts=experts,
                         input_width=width,hidden_width=shape[1],gate_up_type=shape[2],down_type=shape[3],
                         gpu_counts=counts,cpu_rows=cpu_rows,blobs=blobs,
                         boundary='Original final-layer input/routing and unweighted per-pair CPU output before original GPU combine; no new parity claim')
                (target/'inputs.json').write_text(json.dumps(row,indent=2)+'\n');cases.append(dict(directory=str(target),**row))
        result=dict(source_state=data['source_state'],source_catalog=data['source_catalog'],source_pack=data['source_pack'],cases=cases,
                    boundary='Retained source evidence only; not new model arithmetic, CPU worker execution or guest qualification')
        (a.output/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(cases=len(cases),cpu_pairs=[len(c['cpu_rows']) for c in cases])))
if __name__=='__main__':main()
