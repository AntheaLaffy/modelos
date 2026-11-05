#!/usr/bin/env python3
"""Read-only static command/QMD census of an existing serving-family image.

NVIDIA public class headers supply names; counts are not measured stall times.
No packet, descriptor, dependency or image byte is modified.
"""
import argparse
from collections import Counter, defaultdict
import importlib.util
import json
from pathlib import Path
import re
import sys

REPO=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO/'serve/gpu-l1'))
from normalize import find_qmd, bits

def module(name):
    spec=importlib.util.spec_from_file_location(name,REPO/'serve/kernels'/(name+'.py'))
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

p=argparse.ArgumentParser()
p.add_argument('image',type=Path)
p.add_argument('--headers',type=Path,required=True,help='Directory with NVIDIA public clcec0.h and clcec0qmd.h')
p.add_argument('--out',type=Path,required=True)
a=p.parse_args()
stream=module('image-stream');state_reader=module('image-state')
image=json.loads((a.image/'capture/image.json').read_text())
s=json.loads((a.image/'capture/streams.json').read_text())
family=json.loads((a.image/'family.json').read_text())
method_names={int(value,16):name for name,value in re.findall(r'^#define NVCEC0_(\w+)\s+(0x[0-9a-fA-F]+)\s*$',(a.headers/'clcec0.h').read_text(),re.M)}
fields={name:(int(hi),int(lo)) for name,hi,lo in re.findall(r'^#define NVCEC0_QMDV05_00_(\w+)\s+MW\((\d+):(\d+)\)',(a.headers/'clcec0qmd.h').read_text(),re.M)}
selected={k:v for k,v in fields.items() if any(word in k for word in ('INVALIDATE','MEMBAR','PREFETCH','LATCH','DEPENDEN','QMD_TYPE','SELF_COPY','PRE_EXIT')) and not any(word in k for word in ('POINTER','ADDR_','HW_ONLY')) and not k.endswith('_ID')}
reports=[]
for program in family['programs']:
    if program['kind']!='decode' or program['batch']not in(1,4,16,64):continue
    cap=program['captures'][0]
    checkpoint=next(c for c in image['checkpoints']if c['label']==cap['label']+'-after')
    launches=s['launches'][program['first']:program['first']+program['count']]
    inline={};inline_sites=[];roots=set();methods=Counter();values=defaultdict(Counter);fifo_bytes=0;pcas=Counter()
    for launch in launches:
        for entry in launch['entries']:
            data=bytes.fromhex(entry['bytes']);fifo_bytes+=len(data)
            inline.update({address:qmd for _,qmd,address in find_qmd(data,any_geometry=True)})
            inline_sites += [entry['address']+offset+12 for offset,_,_ in find_qmd(data,any_geometry=True)]
            for sub,method,value in stream.method_packets(data):
                # Inline descriptor words are payload, not context-state methods.
                if 0x320<=method<0x4a0:continue
                key=f'sub{sub}:'+method_names.get(method,hex(method))
                methods[key]+=1
                if method not in (0x1b4,):values[key][value]+=1
                if method==0x2b4:
                    roots.add(value<<8)
                if method==0x2c0:pcas[str(value&15)]+=1
    pending=list(roots|inline.keys());qmds={};errors=[];edges=[]
    while pending:
        address=pending.pop()
        if address in qmds:continue
        try:
            q=inline.get(address)
            if q is None:q=state_reader.gpu_bytes(image,checkpoint,address,384)
            assert len(q)==384 and bits(q,471,468)==5,'Not a v5 descriptor'
        except Exception as error:
            errors.append(dict(address=hex(address),error=repr(error)));continue
        qmds[address]=q
        assert len(qmds)<10000,'Unbounded descriptor graph'
        for child in (0,1):
            if bits(q,336+child*8,336+child*8):
                target=bits(q,415+child*32,384+child*32)<<8
                action=bits(q,339+child*8,337+child*8)
                edges.append(dict(source=hex(address),target=hex(target),action=action,prefetch=bits(q,340+child*8,340+child*8)))
                pending.append(target)
    histogram={name:dict(Counter(str(bits(q,*field))for q in qmds.values()))for name,field in selected.items()}
    for i in (0,1):
        for name,hi,lo in [('ENABLE',288,288),('MEMBAR_TYPE',291,291),('REDUCTION_ENABLE',292,292),('REDUCTION_OP',295,293)]:
            histogram[f'RELEASE{i}_{name}']=dict(Counter(str(bits(q,hi+16*i,lo+16*i))for q in qmds.values()))
    types=Counter(bits(q,153,151)for q in qmds.values())
    report=dict(batch=program['batch'],publications=len(launches),fifo_entries=sum(len(l['entries'])for l in launches),fifo_bytes=fifo_bytes,
        inline_QMDs=len(inline),PCAS_roots=len(roots),PCAS_actions=dict(pcas),reachable_unique_QMDs=len(qmds),
        qmd_types=dict(types),qmd_minor_versions=dict(Counter(bits(q,467,464)for q in qmds.values())),minimum_unique_descriptor_bytes=len(qmds)*384,methods=dict(methods),
        method_value_histograms={k:dict(v) for k,v in values.items()},QMD_fields=histogram,edges=edges,descriptor_sites=sorted(qmds),inline_payload_sites=sorted(inline_sites),unresolved=errors)
    reports.append(report)
    print('GPU_STREAM_CENSUS',json.dumps({k:report[k]for k in ['batch','publications','fifo_entries','fifo_bytes','inline_QMDs','PCAS_roots','reachable_unique_QMDs','qmd_types','minimum_unique_descriptor_bytes','unresolved']}),flush=True)
result=dict(boundary='Offline static diagnostic; captured tuned Qwen3-0.6B BF16 decode+sampler program; no GPU run/TCP/timing/token gate. Reachable unique descriptors are not measured executions or DRAM transactions.',
    limits='Hardware-internal auto-invalidations/context switches and descriptor re-fetches are not observable here. Null grids and semaphore reductions are counted separately from kernel grids. No stall-time attribution from counts.',
    header_sources=['https://github.com/NVIDIA/open-gpu-doc/blob/master/classes/compute/clcec0.h','https://github.com/NVIDIA/open-gpu-doc/blob/master/classes/compute/clcec0qmd.h'],programs=reports)
a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(result,indent=2)+'\n')
