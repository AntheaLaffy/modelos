# SPDX-License-Identifier: MIT
"""Original CuTe norm constants, tensors and launch-parameter witnesses."""
import argparse
import json
from pathlib import Path
import struct
from models.qwen3_5.capture import fp8_context,source_graphs,packed
from kernels.capture.recording.inventory import elf_sections,parameter_layout


def threads_per_row(columns):
    # Original RMSNormKernel._compute_threads_per_row in flashinfer/norm/
    # kernels/rmsnorm.py; this pure host policy is shared by fused add.
    for limit,threads in [(64,8),(128,16),(3072,32),(6144,64),(16384,128)]:
        if columns<=limit:return threads
    return 256


def decode(inventory):
    data,tensors,events=fp8_context(inventory);graph=source_graphs(events)[0]
    raw=bytearray(struct.pack('<8sI',b'MOSNRM01',0));cases=[]
    for node in graph['nodes']:
        name=node.get('name','')
        if 'flashinfernormkernelsrmsnormRMSNormKernel' in name:fused=False
        elif 'flashinfernormkernelsfused_add_rmsnormFusedAddRMSNormKernel' in name:fused=True
        else:continue
        p=packed(node['parameters'])
        if len(p)!=52:raise ValueError('Original CuTe norm ABI differs')
        weight=struct.unpack_from('<Q',p,32 if fused else 16)[0]
        tensor=next(t for t in tensors['tensors'] if t['address']==weight and t['dtype']=='torch.bfloat16' and len(t['shape'])==1)
        hidden=tensor['shape'][0];rows=struct.unpack_from('<Q',p,40)[0]
        rows_per_cta=node['block'][0]//threads_per_row(hidden)
        if node['grid']!=[(rows+rows_per_cta-1)//rows_per_cta,1,1]:raise ValueError('Original norm needs another cluster/row layout adapter')
        module=Path(next(v for v in data['launches'] if v.get('function')==node['function'] and v['pid']==graph['pid'] and v['name']==name)['module_paths'][0])
        if parameter_layout(elf_sections(module)[0],name)!=[(v['index'],v['offset'],v['size']) for v in node['parameters']]:raise ValueError('Original norm ELF ABI differs')
        addresses=[struct.unpack_from('<Q',p,at)[0] for at in ([0,16,32] if fused else [0,16,24])]
        sizes=[rows*hidden*2,rows*hidden*2,hidden*2] if fused else [rows*hidden*2,hidden*2,rows*hidden*2]
        raw+=struct.pack('<7I',int(fused),rows,hidden,rows_per_cta,node['block'][0],node['dynamic_shared'],struct.unpack_from('<I',p,48)[0])
        for a,n in zip(addresses,sizes):raw+=struct.pack('<2Q',a,n)
        raw+=struct.pack('<7I',*node['grid'],*node['block'],node['dynamic_shared'])+p
        cases.append(dict(entry=name,module=str(module),weight=tensor['name'],rows=rows,columns=hidden,rows_per_cta=rows_per_cta,threads=node['block'][0],shared=node['dynamic_shared']))
    struct.pack_into('<I',raw,8,len(cases))
    return bytes(raw),dict(format='modelos-qwen35-norm-v1',inventory=str(Path(inventory).resolve()),cases=cases,
        boundary='Original CuTe public host row policy and exact ELF/parameter/tensor joins; no native norm arithmetic or inference')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('inventory',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    raw,report=decode(a.inventory)
    with a.output.open('xb') as f:f.write(raw)
    with a.output.with_suffix('.json').open('x') as f:json.dump(report,f,indent=2)
    print(json.dumps(dict(cases=len(report['cases']),bytes=len(raw),boundary=report['boundary'])))


if __name__=='__main__':main()
