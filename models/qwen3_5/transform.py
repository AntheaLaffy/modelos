# SPDX-License-Identifier: MIT
"""Original Q/K normalization, MRoPE and sigmoid gate arguments."""
import argparse
import json
from pathlib import Path
import struct
from models.qwen3_5.capture import fp8_context,source_graphs,packed
from kernels.capture.recording.inventory import elf_sections,parameter_layout

QK='_fused_qk_rmsnorm_rope_gate_kernel'
GATE='_fused_sigmoid_mul_kernel'


def decode(inventory):
    data,tensors,events=fp8_context(inventory);graph=source_graphs(events)[0]
    raw=bytearray(struct.pack('<8sI',b'MOSQKG01',0));cases=[]
    for node in graph['nodes']:
        if node.get('name') not in [QK,GATE]:continue
        qk=node['name']==QK;args=packed(node['parameters'])
        source=next(t for t in data['triton'] if t['name']==node['name'] and t['function']==node['function'] and t['pid']==graph['pid'])['arguments']
        module=Path(next(v for v in data['launches'] if v.get('function')==node['function'] and v['pid']==graph['pid'] and v['name']==node['name'])['module_paths'][0])
        if parameter_layout(elf_sections(module)[0],node['name'])!=[(p['index'],p['offset'],p['size']) for p in node['parameters']]:raise ValueError('Original transform ELF ABI differs')
        rows=node['grid'][0];sources={}
        if qk:
            if not (source['HAS_PASS'] and source['HAS_GATE'] and source['MROPE']) or source['FP16'] or source['WEIGHT_SHIFT']!=1.0 or source['EXPLICIT_ROPE_FMA']:raise ValueError('Original QK specialization needs another typed adapter')
            qh,kh,dim,rotary=[source[k] for k in ['NUM_Q_HEADS','NUM_KV_HEADS','HEAD_DIM','ROTARY_DIM']]
            strides=struct.unpack_from('<7I',args,80);cache_rows=source['cos_sin_cache_ptr']['shape'][0]
            widths=[2*qh*dim,kh*dim,qh*dim,kh*dim,qh*dim];sizes=[((rows-1)*s+w)*2 for s,w in zip(strides,widths)]
            sizes += [dim*2,dim*2,((cache_rows-1)*strides[5]+rotary)*4,(2*strides[6]+rows)*8,rotary//2*8]
            addresses=struct.unpack_from('<10Q',args)
            words=[1,rows,qh,kh,dim,rotary,node['block'][0],node['dynamic_shared'],cache_rows,*strides]
            for role,index in [('query_weight',5),('key_weight',6),('cos_sin',7),('axis_map',9)]:
                sources[role]=[t['name'] for t in tensors['tensors'] if t['address']==addresses[index] and t['bytes']>=sizes[index]]
                if not sources[role]:raise ValueError('Original QK model operand has no tensor owner: '+role)
        else:
            if source['QUANT'] or source['q_ptr'] is not None or source['s_ptr'] is not None:raise ValueError('Original sigmoid gate uses a different quantization adapter')
            hidden=source['hidden_dim'];head=source['HEAD_DIM'];row,head_stride=struct.unpack_from('<2I',args,24)
            width=(hidden//head-1)*head_stride+head
            # Native binding order: attention input, gate, output.
            addresses=[struct.unpack_from('<Q',args,at)[0] for at in [8,16,0]]
            sizes=[rows*hidden*2,((rows-1)*row+width)*2,rows*hidden*2]
            words=[2,rows,hidden,head,source['BLOCK_H'],node['block'][0],row,head_stride]
        raw+=struct.pack('<I',len(words))+struct.pack('<%dI'%len(words),*words)+struct.pack('<I',len(addresses))
        for a,n in zip(addresses,sizes):raw+=struct.pack('<2Q',a,n)
        raw+=struct.pack('<8I',*node['grid'],*node['block'],node['dynamic_shared'],len(args))+args
        cases.append(dict(entry=node['name'],module=str(module),rows=rows,words=words,sources=sources,argument_bytes=len(args)))
    struct.pack_into('<I',raw,8,len(cases))
    return bytes(raw),dict(format='modelos-qwen35-transform-v1',inventory=str(Path(inventory).resolve()),cases=cases,
        boundary='Original source constants, ELF ABI and model operand identities; runtime token grid and strides, no fixed batch specialization; no native GPU qualification')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('inventory',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    raw,report=decode(a.inventory)
    with a.output.open('xb') as f:f.write(raw)
    with a.output.with_suffix('.json').open('x') as f:json.dump(report,f,indent=2)
    print(json.dumps(dict(cases=len(report['cases']),bytes=len(raw),boundary=report['boundary'])))


if __name__=='__main__':main()
