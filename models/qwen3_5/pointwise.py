# SPDX-License-Identifier: MIT
"""Original typed KV division/FP8 conversion and float-logit call witnesses."""
import argparse
import json
from pathlib import Path
import struct
import subprocess
from models.qwen3_5.capture import fp8_context,source_graphs,packed
from models.qwen3_5.fp8_matrix import bank,live_fields
from kernels.capture.recording.inventory import elf_sections,parameter_layout
from tools.paths import paths


def decode(inventory,evidence):
    data,tensors,events=fp8_context(inventory);graph=source_graphs(events)[0]
    raw=bytearray(struct.pack('<8sI',b'MOSPNT01',0));cases=[];disassembly=[]
    evidence=Path(evidence);evidence.mkdir(parents=True,exist_ok=False)
    for node in graph['nodes']:
        name=node.get('name','')
        if 'DivFunctor' in name:kind=1
        elif 'ConvertToFloat8E4M3fnOp' in name:kind=2
        elif name=='softcap_inplace_logits_kernel':kind=3
        else:continue
        original=packed(node['parameters']);p=bytearray(len(original));sources={}
        module=Path(next(v for v in data['launches'] if v.get('function')==node['function'] and v['pid']==graph['pid'] and v['name']==name)['module_paths'][0])
        sections=elf_sections(module)[0]
        if parameter_layout(sections,name)!=[(v['index'],v['offset'],v['size']) for v in node['parameters']]:raise ValueError('Original pointwise ELF ABI differs')
        if kind==1:
            if len(original)!=656:raise ValueError('Original binary functor layout differs')
            dims=struct.unpack_from('<I',original,8)[0]
            if dims not in (1,2) or original[641:644]!=bytes([15,15,6]):raise ValueError('Original divide needs another tensor/dtype adapter')
            n=struct.unpack_from('<I',original)[0];columns=struct.unpack_from('<I',original,12)[0]
            rows=1 if dims==1 else struct.unpack_from('<I',original,24)[0]
            out_stride,in_stride=([columns,columns] if dims==1 else [v//2 for v in struct.unpack_from('<2I',original,324)])
            if n!=rows*columns:raise ValueError('Original divide element count differs')
            # Only active OffsetCalculator dimensions are initialized/read.
            # Empty BinaryFunctor storage, inactive arrays and padding omitted.
            spans=[(0,4),(8,4),(12,12*dims),(312,12*dims),(616,24),(641,3)]
            for at,width in spans:p[at:at+width]=original[at:at+width]
            addresses=[struct.unpack_from('<Q',original,at)[0] for at in [624,632,616]]
            sizes=[((rows-1)*in_stride+columns)*2,4,((rows-1)*out_stride+columns)*2]
            sources['scale']=[t['name'] for t in tensors['tensors'] if t['address']==addresses[1] and t['dtype']=='torch.float32' and t['bytes']>=4]
            if not sources['scale']:raise ValueError('Original KV scale has no loaded tensor owner')
            words=[rows,columns,in_stride,out_stride]
        elif kind==2:
            if len(original)!=24:raise ValueError('Original FP8 conversion ABI differs')
            n=struct.unpack_from('<I',original)[0];words=[n,node['block'][0],8]
            addresses=[struct.unpack_from('<Q',original,at)[0] for at in [16,8]];sizes=[n*2,n]
            p[:4]=original[:4];p[8:24]=original[8:24]
            if not disassembly:
                tool=paths['venvs']/'perf-sglang/lib/python3.12/site-packages/triton/backends/nvidia/bin/cuobjdump'
                command=[str(tool),'--dump-sass','--function',name,str(module)];target=evidence/'convert.sass'
                with target.open('x') as stream:r=subprocess.run(command,stdout=stream,stderr=subprocess.PIPE,text=True)
                (evidence/'convert.stderr').write_text(r.stderr)
                if r.returncode:raise RuntimeError('Original conversion disassembly failed: '+r.stderr)
                base,count=bank(sections,name);mask,reads,environment=live_fields(target.read_text(),base,count)
                if count!=24 or any(mask[4:8]):raise ValueError('Original conversion reads functor state needing a typed adapter')
                disassembly.append(dict(command=command,file=str(target),parameter_base=base,parameter_bytes=count,reads=reads,environment=environment))
        else:
            a=next(v for v in data['triton'] if v['name']==name and v['function']==node['function'] and v['pid']==graph['pid'])['arguments']
            if a['APPLY_SOFTCAP'] or not a['CAST_TO_FP32'] or len(original)!=48:raise ValueError('Original logits need another arithmetic adapter')
            rows=node['grid'][1];columns,in_stride=struct.unpack_from('<2I',original,8);out_stride=struct.unpack_from('<I',original,24)[0]
            words=[rows,columns,in_stride,out_stride,a['BLOCK_SIZE'],node['block'][0],node['dynamic_shared']]
            addresses=[struct.unpack_from('<Q',original,at)[0] for at in [0,16]];sizes=[((rows-1)*in_stride+columns)*2,((rows-1)*out_stride+columns)*4]
            p[:28]=original[:28];p[32:]=original[32:]
        raw+=struct.pack('<2I',kind,len(words))+struct.pack('<%dI'%len(words),*words)+struct.pack('<I',len(addresses))
        for a,n in zip(addresses,sizes):raw+=struct.pack('<2Q',a,n)
        raw+=struct.pack('<8I',*node['grid'],*node['block'],node['dynamic_shared'],len(p))+p
        cases.append(dict(entry=name,module=str(module),kind=kind,words=words,sources=sources,parameter_bytes=len(p)))
    struct.pack_into('<I',raw,8,len(cases))
    return bytes(raw),dict(format='modelos-qwen35-pointwise-v1',inventory=str(Path(inventory).resolve()),cases=cases,disassembly=disassembly,
        boundary='Original PyTorch OffsetCalculator/public loop ABI and SGLang logits cast; inactive fields/empty functors/padding normalized; no native arithmetic or inference')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('inventory',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    raw,report=decode(a.inventory,a.output.with_suffix('.sass'))
    with a.output.open('xb') as f:f.write(raw)
    with a.output.with_suffix('.json').open('x') as f:json.dump(report,f,indent=2)
    print(json.dumps(dict(cases=len(report['cases']),bytes=len(raw),boundary=report['boundary'])))


if __name__=='__main__':main()
