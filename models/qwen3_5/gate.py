# SPDX-License-Identifier: MIT
"""Original BF16 projections through the common GEMV/WMMA ABI."""
import argparse
import json
from pathlib import Path
import struct
from models.qwen3_5.capture import fp8_context,source_graphs,packed
from kernels.capture.recording.inventory import elf_sections,parameter_layout


def decode(inventory,*,linear_variants=False):
    data,tensors,events=fp8_context(inventory,linear_variants=linear_variants)
    names={t['name'] for t in tensors['tensors'] if t['name'].endswith('.linear_attn.in_proj_ba.weight')}
    return decode_graphs(inventory,data,tensors,source_graphs(events,linear_variants=linear_variants),names)


def decode_graphs(inventory,data,tensors,graphs,weight_names):
    raw=bytearray(struct.pack('<8sI',b'MOSBA001',0));cases=[];seen=set()
    for graph in graphs:
        for i,node in enumerate(graph['nodes']):
            name=node.get('name','');vector='gemvx' in name;tensor=any(entry in name for entry in ('cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x64_64x3_tn_align8','cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_256x64_32x4_tn_align8'))
            matrix=tensor or any(entry in name for entry in ('cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x2_tn_align8','cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_128x2_tn_align8'))
            if not vector and not matrix:continue
            p=bytearray(packed(node['parameters']));weight=struct.unpack_from('<Q',p,0 if vector else 352 if tensor else 288)[0]
            names=[t['name'] for t in tensors['tensors'] if t['address']==weight and t['name'] in weight_names]
            if not names:continue
            if vector:
                k,n=struct.unpack_from('<2I',p,64);m=1;splits=1
                addresses=[struct.unpack_from('<Q',p,at)[0] for at in [16,0,32]];sizes=[k*2,n*k*2,n*2];nodes=[node]
            else:
                m,n,k=struct.unpack_from('<3I',p);splits=struct.unpack_from('<I',p,32)[0];actual=struct.unpack_from('<I',p,20)[0]
                addresses=[struct.unpack_from('<Q',p,at)[0] for at in ([344,352,360,368] if tensor else [280,288,296,304])];sizes=[m*k*2,n*k*2,m*n*2,m*n*actual*2]
                semaphore=struct.unpack_from('<Q',p,48)[0] if tensor else 0
                if semaphore:
                    if addresses[2]!=addresses[3]:raise ValueError('Original serial BF16 source/output differ')
                    addresses.append(semaphore)
                    tiles=struct.unpack_from('<I',p,12)[0]*struct.unpack_from('<I',p,16)[0]
                    sizes=[m*k*2,n*k*2,m*n*2,m*n*2,tiles*4];nodes=[node]
                elif splits>1:
                    reduction=graph['nodes'][i+1]
                    if 'splitKreduce_kernel' not in reduction.get('name',''):raise ValueError('Original gate matrix lacks its split reduction')
                    nodes=[node,reduction]
                else:
                    if addresses[2]!=addresses[3]:raise ValueError('Original unsplit BF16 source/output differ')
                    addresses=addresses[:3];sizes=sizes[:3];nodes=[node]
            key=(tuple(names),m,n,k,splits,name)
            if key in seen:continue
            seen.add(key)
            raw+=struct.pack('<5I',m,n,k,splits,len(addresses))
            for a,size in zip(addresses,sizes):raw+=struct.pack('<2Q',a,size)
            entries=[]
            for j,call in enumerate(nodes):
                module=Path(next(v for v in data['launches'] if v.get('function')==call['function'] and v['pid']==graph['pid'] and v['name']==call['name'])['module_paths'][0])
                if parameter_layout(elf_sections(module)[0],call['name'])!=[(p['index'],p['offset'],p['size']) for p in call['parameters']]:raise ValueError('Original gate ELF ABI differs')
                ref=bytearray(packed(call['parameters']))
                if matrix:
                    if j==0 and tensor:ref[338:344]=bytes(6) # BF16 bound to pointer alignment.
                    elif j==0:ref[260:264]=bytes(4) # Alignment, not a source scalar.
                    elif j==1:
                        ref[60:64]=bytes(4) # Params-to-pointer alignment.
                        ref[96:112]=bytes(16) # Host scalar mode ignores device alpha/beta.
                raw+=struct.pack('<8I',*call['grid'],*call['block'],call['dynamic_shared'],len(ref))+ref
                entries.append(dict(entry=call['name'],module=str(module),grid=call['grid'],block=call['block'],shared=call['dynamic_shared']))
            cases.append(dict(rows=m,columns=n,inner=k,splits=splits,weight_names=names,entries=entries))
    struct.pack_into('<I',raw,8,len(cases))
    return bytes(raw),dict(format='modelos-qwen35-gate-v1',inventory=str(Path(inventory).resolve()),cases=cases,
        boundary='Original source calls and common BF16 factories; C++ padding and inactive host-mode scalar pointers normalized; no native arithmetic qualification')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('inventory',type=Path);p.add_argument('--linear-variants',action='store_true');p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    raw,report=decode(a.inventory,linear_variants=a.linear_variants)
    with a.output.open('xb') as f:f.write(raw)
    with a.output.with_suffix('.json').open('x') as f:json.dump(report,f,indent=2)
    print(json.dumps(dict(cases=len(report['cases']),bytes=len(raw),boundary=report['boundary'])))


if __name__=='__main__':main()
