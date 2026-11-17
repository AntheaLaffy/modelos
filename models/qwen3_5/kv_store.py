# SPDX-License-Identifier: MIT
"""Original SGLang public StoreKVCacheParams, joined to serving graphs/ELF."""
import argparse
import json
from pathlib import Path
import re
import struct
import subprocess
from models.qwen3_5.capture import fp8_context,source_graphs,packed
from kernels.capture.recording.inventory import elf_sections,parameter_layout


def decode(inventory):
    data,_,events=fp8_context(inventory);graph=source_graphs(events)[0]
    raw=bytearray(struct.pack('<8sI',b'MOSKV001',0));cases=[]
    for node in graph['nodes']:
        if 'store_kvcache_kernel' not in node.get('name',''):continue
        name=subprocess.check_output(['c++filt',node['name']],text=True).strip()
        template=re.search(r'store_kvcache_kernel<([0-9]+)l?, ([0-9]+)l?, ([0-9]+)u?, (?:true|false), (long|int)>',name)
        if not template:raise ValueError('Original KV-store template is unsupported: '+name)
        key,value,threads=map(int,template.groups()[:3]);index=8 if template[4]=='long' else 4
        p=bytearray(packed(node['parameters']))
        if len(p)!=104:raise ValueError('Original StoreKVCacheParams extent differs')
        module=Path(next(n for n in data['launches'] if n.get('function')==node['function'] and n['pid']==graph['pid'] and n['name']==node['name'])['module_paths'][0])
        if parameter_layout(elf_sections(module)[0],node['name'])!=[(v['index'],v['offset'],v['size']) for v in node['parameters']]:raise ValueError('Original KV-store ELF ABI differs')
        pointers=struct.unpack_from('<5Q',p);strides=struct.unpack_from('<5q',p,40);rows=struct.unpack_from('<I',p,80)[0];slots,skip=struct.unpack_from('<2q',p,88)
        widths=[key,value,key,value,index];counts=[rows,rows,slots,slots,rows]
        byte_strides=[*strides[:4],strides[4]*index]
        if any(n<=0 for n in counts) or any(s<w for s,w in zip(byte_strides,widths)):raise ValueError('Original KV-store stride/extent differs')
        views=[(a,(n-1)*s+w) for a,n,s,w in zip(pointers,counts,byte_strides,widths)]
        p[84:88]=bytes(4) # C++ alignment padding, never an operand.
        raw+=struct.pack('<7IQq',key,value,threads,node['block'][1],index,rows,0,slots,skip)
        raw+=struct.pack('<5Q',*strides)
        for a,n in views:raw+=struct.pack('<2Q',a,n)
        raw+=struct.pack('<7I',*node['grid'],*node['block'],node['dynamic_shared'])+p
        cases.append(dict(entry=node['name'],module=str(module),rows=rows,slots=slots,skip=skip,strides=strides,views=views,
            grid=node['grid'],block=node['block'],shared=node['dynamic_shared'],key_bytes=key,value_bytes=value,threads=threads,index_bytes=index))
    struct.pack_into('<I',raw,8,len(cases))
    return bytes(raw),dict(format='modelos-qwen35-kv-store-v1',inventory=str(Path(inventory).resolve()),cases=cases,
        boundary='Original public SGLang host struct and ELF ABI; only C++ padding normalized; no native GPU execution or KV contents inspected')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('inventory',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    raw,report=decode(a.inventory)
    with a.output.open('xb') as f:f.write(raw)
    with a.output.with_suffix('.json').open('x') as f:json.dump(report,f,indent=2)
    print(json.dumps(dict(cases=len(report['cases']),bytes=len(raw),boundary=report['boundary'])))


if __name__=='__main__':main()
