# SPDX-License-Identifier: MIT
"""Original dense SiLU and PyTorch embedding ABI witnesses."""
import argparse
import json
from pathlib import Path
import struct
from models.qwen3_5.capture import fp8_context,source_graphs,packed
from kernels.capture.recording.inventory import elf_sections,parameter_layout


def decode(inventory):
    data,tensors,events=fp8_context(inventory);graph=source_graphs(events)[0]
    raw=bytearray(struct.pack('<8sI',b'MOSTNS01',0));cases=[]
    for node in graph['nodes']:
        name=node.get('name','')
        if 'act_and_mul_kernel' in name:kind=1
        elif 'indexSelectSmallIndex' in name:kind=2
        else:continue
        p=bytearray(packed(node['parameters']));sources={}
        module=Path(next(v for v in data['launches'] if v.get('function')==node['function'] and v['pid']==graph['pid'] and v['name']==name)['module_paths'][0])
        if parameter_layout(elf_sections(module)[0],name)!=[(v['index'],v['offset'],v['size']) for v in node['parameters']]:raise ValueError('Original tensor ELF ABI differs')
        if kind==1:
            columns,rows=struct.unpack_from('<2I',p,16);words=[rows,columns]
            addresses=[struct.unpack_from('<Q',p,at)[0] for at in [0,8]];sizes=[rows*columns*4,rows*columns*2]
            if len(p)!=64 or p[24:32]!=bytes(8) or p[36:60]!=bytes(24):raise ValueError('Original SiLU uses another filtering/clamp adapter')
            p[60:64]=bytes(4)
        else:
            if len(p)!=672:raise ValueError('Original embedding TensorInfo ABI differs')
            rows=struct.unpack_from('<I',p,440)[0];columns=struct.unpack_from('<I',p,656)[0];vocab=struct.unpack_from('<Q',p,664)[0]
            words=[rows,columns,vocab,node['grid'][0]]
            addresses=[struct.unpack_from('<Q',p,at)[0] for at in [432,216,0]];sizes=[rows*8,vocab*columns*2,rows*columns*2]
            sources['weight']=[t['name'] for t in tensors['tensors'] if t['address']==addresses[1] and t['bytes']>=sizes[1]]
            if not sources['weight']:raise ValueError('Original embedding weight has no tensor owner')
            original=p;p=bytearray(len(p))
            for base,dims in [(0,2),(216,2),(432,1)]:
                for at,width in [(0,8),(8,4*dims),(108,4*dims),(208,4)]:p[base+at:base+at+width]=original[base+at:base+at+width]
            p[648:660]=original[648:660];p[664:672]=original[664:672]
        raw+=struct.pack('<2I',kind,len(words))+struct.pack('<%dI'%len(words),*words)+struct.pack('<I',len(addresses))
        for a,n in zip(addresses,sizes):raw+=struct.pack('<2Q',a,n)
        raw+=struct.pack('<8I',*node['grid'],*node['block'],node['dynamic_shared'],len(p))+p
        cases.append(dict(kind=kind,entry=name,module=str(module),words=words,sources=sources,parameter_bytes=len(p)))
    struct.pack_into('<I',raw,8,len(cases))
    return bytes(raw),dict(format='modelos-qwen35-tensor-v1',inventory=str(Path(inventory).resolve()),cases=cases,
        boundary='Shared original factories against public ActivationParams/TensorInfo; inactive dimensions/padding normalized, no native math or inference')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('inventory',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    raw,report=decode(a.inventory)
    with a.output.open('xb') as f:f.write(raw)
    with a.output.with_suffix('.json').open('x') as f:json.dump(report,f,indent=2)
    print(json.dumps(dict(cases=len(report['cases']),bytes=len(raw),boundary=report['boundary'])))


if __name__=='__main__':main()
