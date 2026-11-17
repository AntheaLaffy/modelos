#!/usr/bin/env python3
"""Join witnessed launches to exact ELF modules; never infer execution from cache."""
import argparse
from collections import Counter

import json
from pathlib import Path
import struct

def elf_sections(path):
    blob=path.read_bytes()
    if blob[:5] != b'\x7fELF\x02':
        return {}, []
    start=struct.unpack_from('<Q',blob,40)[0]
    size,count,names=struct.unpack_from('<HHH',blob,58)
    headers=[struct.unpack_from('<IIQQQQIIQQ',blob,start+i*size) for i in range(count)]
    strings=blob[headers[names][4]:headers[names][4]+headers[names][5]]
    result={}
    for i,h in enumerate(headers):
        name=strings[h[0]:].split(b'\0',1)[0].decode()
        result[name]={'bytes':h[5], 'registers':h[7]>>24 if name.startswith('.text.') else None,
                     'data':b'' if h[1]==8 else blob[h[4]:h[4]+h[5]], 'header':h, 'index':i}
    relocations=[{'section':name,'target':next((n for n,v in result.items() if v['index']==item['header'][7]),'unknown'),
                  'bytes':item['bytes']} for name,item in result.items() if item['header'][1] in (4,9) and item['bytes']]
    return result,relocations

def entry_payload(sections,name):
    selected={}
    for key,value in sections.items():
        relevant=key in ('.text.'+name,'.nv.info.'+name,'.nv.shared.'+name)
        relevant|=key.startswith('.nv.global') or (key.startswith('.nv.constant') and (key.endswith('.'+name) or key.rsplit('.',1)[-1].startswith('constant')))
        if relevant:
            selected[key]=(value['header'][1],value['data'])
    return tuple(sorted(selected.items()))

def parameter_layout(sections,name):
    data=sections.get('.nv.info.'+name,{}).get('data',b'')
    result=[];at=0
    while at+4<=len(data):
        form,kind,width=struct.unpack_from('<BBH',data,at)
        size=width if form==4 else 0
        if at+4+size>len(data):
            break
        if form==4 and kind==0x17 and size==12:
            ordinal,offset,flags=struct.unpack_from('<HHI',data,at+8)
            result.append((ordinal,offset,flags>>18))
        at+=4+size
    return sorted(result)

def rows(path,pattern,*,events=None,counts=None):
    result=[]
    for p in sorted(path.glob(pattern)):
        with p.open() as stream:
            for line in stream:
                if not line.strip():continue
                row=json.loads(line)
                if counts is not None:counts[row.get('event')]+=1
                if events is not None and row.get('event') not in events:continue
                row.setdefault('pid',int(p.stem.rsplit('-',1)[-1]));result.append(row)
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument('run',type=Path)
    p.add_argument('--output',type=Path,help='Inventory JSON destination; defaults to docs/kernels/inventory.json')
    a=p.parse_args()
    modules={}
    names={}
    payloads={}
    layouts={}
    for path in sorted(a.run.glob('module-*.cubin')):
        sections,relocs=elf_sections(path)
        modules[path.name]={'bytes': path.stat().st_size, 'relocations': relocs}
        for name in sections:
            if name.startswith('.text.'):
                names.setdefault(name[6:],[]).append(path.name)
                payloads[path.name,name[6:]]=entry_payload(sections,name[6:])
                layouts[path.name,name[6:]]=parameter_layout(sections,name[6:])
    cupti_counts=Counter()
    cupti=rows(a.run,'cupti-*.jsonl',events={'module','gap','launch','graph','graph_launch'},counts=cupti_counts)
    triton=rows(a.run,'triton-*.jsonl')
    graph_events=rows(a.run,'graphs-*.jsonl')
    snapshots={};selected_graphs=[];graph_kernels=[]
    def flatten(nodes):
        for node in nodes:
            if node['type']==0:yield node
            yield from flatten(node.get('children',[]))
    for event in graph_events:
        key=(event['pid'],event.get('executable'))
        if event['event']=='graph_nodes':snapshots[key]=event
        elif event['event']=='graph_replay' and event['phase']!='startup':
            snapshot=snapshots.get(key)
            if snapshot is None:raise ValueError('Replay without a captured live template: '+str(key))
            selected_graphs.append({'pid':event['pid'],'phase':event['phase'],'executable':event['executable'],
                                    'kernel_nodes':len(list(flatten(snapshot['nodes'])))})
            for node in flatten(snapshot['nodes']):
                graph_kernels.append({**node,'event':'launch','pid':event['pid'],'phase':event['phase'],
                                      'observation':'replayed graph template; parameters at instantiate time',
                                      'executable':event['executable']})
    functions={(r['pid'],r['function']):r for r in triton if r.get('function')}
    launches=[];seen=set()
    for row in [*cupti,*graph_kernels]:
        if row['event']!='launch':
            continue
        key=(row['pid'],row['phase'],row['name'],tuple(row['grid']),tuple(row['block']),
             row.get('dynamic_shared'),row.get('observation','driver call'),row.get('function'))
        if key in seen:continue
        seen.add(key)
        candidates=names.get(row['name'],[])
        hint=functions.get((row['pid'],row.get('function')))
        if hint is None:
            options=[r for r in triton if r['pid']==row['pid'] and r['name']==row['name'] and
                     r['phase']==row['phase'] and r['grid']==row['grid']]
            if len({r.get('module_id') for r in options})==1 and options:hint=options[0]
        if hint and hint.get('module_load_events')==1:
            path='module-%d-%d.cubin'%(row['pid'],hint['module_id'])
            assert path in candidates,(row['name'],path,candidates)
            candidates=[path];row['module_identity_evidence']='single module-loaded callback during exact Triton function initialization'
        row['observation']=row.get('observation','driver launch call')
        row['name_candidates']=[str(a.run/name) for name in candidates]
        if row['parameters']:
            witness=[(p['index'],p['offset'],p['size']) for p in row['parameters']]
            candidates=[name for name in candidates if layouts[name,row['name']]==witness]
        row['modules']=[{'path': str(a.run / name), **modules[name]} for name in candidates]
        row['module_paths']=[str(a.run/name) for name in candidates]
        row['entry_payload_sources']=[str(a.run/name)+':'+row['name'] for name in candidates]
        same_payload=len({payloads[name,row['name']] for name in candidates})==1
        row['identity']='exact module' if len(row['module_paths'])==1 else 'unknown' if not candidates else 'ambiguous'
        if len(row['module_paths'])>1 and same_payload:
            row['identity']='identical entry payload; distinct containers'
        launches.append(row)
    output=a.output or Path(__file__).resolve().parents[3]/'docs/kernels/inventory.json'
    output.parent.mkdir(parents=True,exist_ok=True)
    summary={'run':str(a.run),'cupti_events':sum(cupti_counts.values()),'triton_launch_classes':len(triton),
             'cuda_launch_classes':len(launches),'module_count':len(modules),
             'module_bytes':sum(x['bytes'] for x in modules.values()),
             'module_dump_gaps':[x for x in cupti if x['event']=='module' and not x['saved']],
             'other_gaps':[x for x in cupti if x['event']=='gap'],
             'unresolved_launches':sum(x['identity'] in ('unknown','ambiguous') for x in launches),
             'graph_template_errors':[x for x in graph_events if x['event']=='graph_error'],
             'replayed_graph_templates':selected_graphs,
             'replayed_graph_kernel_classes':sum(x['observation'].startswith('replayed') for x in launches),
             'graph_parameter_scope':'parameters are observed at instantiate; graph-exec update mutations and DAG edges are not captured',
             'graphs':[x for x in cupti if x['event']=='graph'],
             'graph_launches':[{'pid':pid,'phase':phase,'executable':executable,'count':count}
                 for (pid,phase,executable),count in Counter((x['pid'],x['phase'],x['executable']) for x in cupti if x['event']=='graph_launch').items()],
             'triton':triton,'launches':launches,'modules':modules}
    output.write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k not in ('triton','launches','modules','graphs','graph_launches','replayed_graph_templates')},indent=2))
    print('GRAPH_ERRORS',len(summary['graph_template_errors']))

if __name__=='__main__':
    main()
