# SPDX-License-Identifier: MIT
"""Original FP8 shape frames from a replayed full-model CUDA graph, CPU only."""
import argparse,json,struct,subprocess
from pathlib import Path
from models.qwen3_5.capture import packed,source_graphs
from models.qwen3_5.fp8_matrix import HEADER,PATCH,SITES,bank,live_fields
from kernels.capture.recording.inventory import elf_sections,parameter_layout
from tools.paths import paths


def frame(node,reset,mask):
    original=packed(node['parameters']);r=reset['memset'];allocation=r['allocation']
    if len(original)!=736 or len(mask)!=736 or allocation['status'] or not allocation['bytes']:
        raise ValueError('Need original XMMA parameter ABI and workspace owner')
    if r['value'] or r['height']!=1 or r['span_bytes']!=r['payload_bytes'] or not r['span_bytes']:
        raise ValueError('Original reset needs another footprint adapter')
    m,n,k=struct.unpack_from('<3I',original,156)
    if not all((m,n,k)):raise ValueError('Empty original matrix shape')
    for at,stride in [(168,k),(176,k),(184,n),(192,n)]:
        if struct.unpack_from('<Q',original,at)[0]!=stride:raise ValueError('Original matrix stride differs')
    workspace=allocation['bytes'];base=allocation['base'];sizes=[m*k,n*k,m*n*2,4,4,workspace]
    patches=[];clean=bytearray(a if live else 0 for a,live in zip(original,mask))
    for offset,role in SITES:
        if not all(mask[offset:offset+8]):raise ValueError('Operand site is not an original live field')
        pointer=struct.unpack_from('<Q',original,offset)[0];addend=pointer-base if role==5 else 0
        if role==5 and not 0<=addend<workspace:raise ValueError('Workspace pointer exceeds actual owner')
        patches.append(PATCH.pack(role,offset,sizes[role],addend));clean[offset:offset+8]=bytes(8)
    if struct.unpack_from('<Q',original,16)[0]!=struct.unpack_from('<Q',original,48)[0]:raise ValueError('Original output aliases differ')
    reset_offset=r['destination']-base
    if struct.unpack_from('<Q',original,392)[0]!=r['destination'] or not 0<=reset_offset<=workspace-r['span_bytes']:
        raise ValueError('Reset has no original counter owner')
    at=HEADER.size+len(patches)*PATCH.size
    return HEADER.pack(b'MOSF8P01',1,736,len(patches),HEADER.size,at,at+736,
        m,n,k,*node['grid'],*node['block'],node['dynamic_shared'],r['span_bytes'],workspace,reset_offset)+b''.join(patches)+clean


def decode(inventory,evidence):
    data=json.loads(Path(inventory).read_text());root=Path(data['run'])
    events=[json.loads(l) for p in root.glob('graphs-*.jsonl') for l in p.open()]
    graphs=source_graphs(events);evidence=Path(evidence);evidence.mkdir(exist_ok=False)
    tool=paths['venvs']/'perf-sglang/lib/python3.12/site-packages/triton/backends/nvidia/bin/cuobjdump'
    disassembly={};cases=[];frames={};raw=bytearray(struct.pack('<8sI',b'MOSF8B01',0))
    for graph in graphs:
        nodes=graph['nodes']
        for node in nodes:
            name=node.get('name','')
            if not name.startswith('sm89_xmma_gemm_e4m3bf16_e4m3f32_f32_tn_n_'):continue
            original=packed(node['parameters']);shape=struct.unpack_from('<3I',original,156)
            # All observed decode16 projections; other shapes stay in their
            # existing exact-shape banks and are not inferred from these.
            if shape[0]!=16:continue
            launches=[r for r in data['launches'] if (r['pid'],r.get('function'),r['name'])==(graph['pid'],node['function'],name)]
            modules={p for r in launches for p in r['module_paths']}
            if len(modules)!=1:raise ValueError('Original graph module identity unavailable')
            module=Path(next(iter(modules)));key=(str(module),name)
            if key not in disassembly:
                sections=elf_sections(module)[0];base,count=bank(sections,name)
                if count!=736 or parameter_layout(sections,name)!=[(r['index'],r['offset'],r['size'])for r in node['parameters']]:raise ValueError('Original graph/ELF parameter ABI differs')
                path=evidence/(str(len(disassembly))+'.sass');command=[str(tool),'--dump-sass','--function',name,str(module)]
                with path.open('x')as f:result=subprocess.run(command,stdout=f,stderr=subprocess.PIPE,text=True)
                path.with_suffix('.stderr').write_text(result.stderr)
                if result.returncode:raise RuntimeError('Original cuobjdump failed')
                mask,reads,environment=live_fields(path.read_text(),base,count)
                disassembly[key]=dict(mask=mask,reads=reads,environment=environment,file=str(path),command=command)
            mask=disassembly[key]['mask']
            resets=[n for n in nodes if n['index']<node['index'] and n['type']==2 and n.get('memset',{}).get('destination')==struct.unpack_from('<Q',original,392)[0]]
            quants=[n for n in nodes if n['index']<node['index'] and n.get('name')=='_static_quant_fp8' and struct.unpack_from('<Q',packed(n['parameters']),8)[0]==struct.unpack_from('<Q',original)[0] and struct.unpack_from('<Q',packed(n['parameters']),16)[0]==struct.unpack_from('<Q',original,72)[0]]
            if not resets or not quants:raise ValueError('Original graph reset/quantizer dataflow missing')
            reset=max(resets,key=lambda n:n['index']);quant=max(quants,key=lambda n:n['index']);q=packed(quant['parameters'])
            value=frame(node,reset,mask)
            if shape in frames:
                if frames[shape]!=value:raise ValueError('Source selects different original plans for one exact shape')
                continue
            frames[shape]=value
            triton=next(r for r in data['triton']if(r['pid'],r['function'],r['name'])==(graph['pid'],quant['function'],quant['name']))
            stride,columns,lo,hi=struct.unpack_from('<4I',q,24)
            if (columns,stride)!=(shape[2],shape[2]) or quant['grid']!=[shape[0],1,1]:raise ValueError('Original quantizer row geometry differs')
            allocation=reset['memset']['allocation'];views=[(struct.unpack_from('<Q',original,at)[0],size)for at,size in [(0,shape[0]*shape[2]),(8,shape[1]*shape[2]),(48,shape[0]*shape[1]*2),(72,4),(80,4)]]
            # Same symbolic zero-buffer view used by the existing matrix-bank
            # control adapter. The runtime binds its actual retained zeros.
            views.extend([(allocation['base'],allocation['bytes']),(0x600000000,reset['memset']['span_bytes']),(struct.unpack_from('<Q',q)[0],shape[0]*shape[2]*2)])
            raw+=struct.pack('<I',len(value))+value+struct.pack('<7I',quant['grid'][0],columns,stride,triton['arguments']['BLOCK'],quant['block'][0],lo,hi)
            for address,size in views:raw+=struct.pack('<QQ',address,size)
            reference=bytes(a if live else 0 for a,live in zip(original,mask))
            raw+=struct.pack('<7I',*quant['grid'],*quant['block'],quant['dynamic_shared'])+q+reference
            cases.append(dict(shape=shape,module=str(module),entry=name,grid=node['grid'],block=node['block'],shared=node['dynamic_shared'],graph=graph['executable'],phase=graph['phase'],node=node['index'],reset=reset['memset'],selected_bytes=sum(mask)))
    if not cases:raise ValueError('No observed decode16 FP8 graph templates')
    struct.pack_into('<I',raw,8,len(cases))
    return bytes(raw),dict(format='modelos-qwen35-fp8-graph-source-v1',inventory=str(Path(inventory).resolve()),cases=cases,disassembly=[{k:v for k,v in r.items()if k!='mask'}for r in disassembly.values()],boundary='Original replayed full-model graph/ELF/SASS live fields, actual reset workspace owners; exact decode16 shapes only. Snapshot data, no GPU, replacement math or new runtime. Node index joins matching dataflow witnesses; no reconstruction of unrecorded graph DAG edges.')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('inventory',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    raw,report=decode(a.inventory,a.output.with_suffix('.sass'))
    with a.output.open('xb')as f:f.write(raw)
    with a.output.with_suffix('.json').open('x')as f:json.dump(report,f,indent=2);f.write('\n')
    print(json.dumps(dict(cases=len(report['cases']),shapes=[r['shape']for r in report['cases']],bytes=len(raw))))
if __name__=='__main__':main()
