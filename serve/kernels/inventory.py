#!/usr/bin/env python3
"""Join witnessed launches to exact ELF modules; never infer execution from cache."""
import argparse
from collections import Counter
import hashlib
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
                     'data':blob[h[4]:h[4]+h[5]], 'header':h, 'index':i}
    relocations=[{'section':name,'target':next((n for n,v in result.items() if v['index']==item['header'][7]),'unknown'),
                  'bytes':item['bytes']} for name,item in result.items() if item['header'][1] in (4,9) and item['bytes']]
    return result,relocations

def rows(path,pattern):
    return [json.loads(line) for p in sorted(path.glob(pattern)) for line in p.read_text().splitlines() if line]

def main():
    p=argparse.ArgumentParser()
    p.add_argument('run',type=Path)
    a=p.parse_args()
    modules={}
    names={}
    for path in sorted(a.run.glob('module-*.cubin')):
        sections,relocs=elf_sections(path)
        sha=hashlib.sha256(path.read_bytes()).hexdigest()
        modules[path.name]={'sha256':sha,'bytes':path.stat().st_size,'relocations':relocs}
        for name in sections:
            if name.startswith('.text.'):
                names.setdefault(name[6:],[]).append(path.name)
    cupti=rows(a.run,'cupti-*.jsonl')
    triton=rows(a.run,'triton-*.jsonl')
    launches=[]
    for row in cupti:
        if row['event']!='launch':
            continue
        candidates=names.get(row['name'],[])
        row['modules']=[{'path':str(a.run/name), **modules[name]} for name in candidates]
        row['module_hashes']=sorted(set(modules[name]['sha256'] for name in candidates))
        row['identity']='exact module' if len(row['module_hashes'])==1 else 'unknown' if not candidates else 'ambiguous'
        launches.append(row)
    output=Path(__file__).resolve().parents[2]/'docs/kernels'
    output.mkdir(parents=True,exist_ok=True)
    summary={'run':str(a.run),'cupti_events':len(cupti),'triton_launch_classes':len(triton),
             'cuda_launch_classes':len(launches),'module_count':len(modules),
             'module_bytes':sum(x['bytes'] for x in modules.values()),
             'module_dump_gaps':[x for x in cupti if x['event']=='module' and not x['saved']],
             'other_gaps':[x for x in cupti if x['event']=='gap'],
             'unresolved_launches':sum(x['identity']!='exact module' for x in launches),
             'graphs':[x for x in cupti if x['event']=='graph'],
             'graph_launches':[{'pid':pid,'phase':phase,'executable':executable,'count':count}
                 for (pid,phase,executable),count in Counter((x['pid'],x['phase'],x['executable']) for x in cupti if x['event']=='graph_launch').items()],
             'triton':triton,'launches':launches,'modules':modules}
    (output/'inventory.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k not in ('triton','launches','modules','graphs','graph_launches')},indent=2))
    for row in launches:
        if row['phase'].startswith('128-128'):
            print('LAUNCH',row['phase'],row['name'][:180],row['grid'],row['block'],row['registers'],row['dynamic_shared'],row['identity'])

if __name__=='__main__':
    main()
