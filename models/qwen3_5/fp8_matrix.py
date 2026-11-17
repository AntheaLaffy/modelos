# SPDX-License-Identifier: MIT
"""Original FP8 XMMA operand and workspace templates from SASS/graph evidence."""
import argparse
import json
from pathlib import Path
import re
import struct
import subprocess
from models.qwen3_5.capture import fp8_context,source_graphs,packed
from kernels.capture.recording.inventory import elf_sections,parameter_layout
from tools.paths import paths

HEADER=struct.Struct('<8s17I2Q')
PATCH=struct.Struct('<IIQQ')
SITES=((0,0),(8,1),(16,2),(48,2),(72,3),(80,4),(376,5),(392,5),(400,5))


def bank(sections,name):
    data=sections['.nv.info.'+name]['data'];at=0
    while at+4<=len(data):
        form,kind,size=struct.unpack_from('<BBH',data,at);width=size if form==4 else 0
        if kind==0x0a:
            _,base,count=struct.unpack_from('<IHH',data,at+4);return base,count
        at+=4+width
    raise ValueError('Original XMMA parameter-bank metadata missing')


def live_fields(sass,base,count):
    """Actual literal constant reads, not pointer scanning of host padding.

    LDC widths come from the original ISA. Ordinary instruction constant
    operands are 32-bit. Indirect C0 indexing needs a separate def-use case.
    The template's known pointer roles have been traced to LDG/STG/ATOM uses.
    """
    live=bytearray(count);reads=[];environment=[]
    for line_no,line in enumerate(sass.splitlines(),1):
        if re.search(r'c\[0x0\]\[(?!0x)',line):raise ValueError('Indirect original C0 indexing needs its own ABI adapter')
        for match in re.finditer(r'c\[0x0\]\[0x([0-9a-f]+)\]',line):
            offset=int(match[1],16)-base
            if offset<0 or offset>=count:
                environment.append(dict(line=line_no,bank_offset=offset+base));continue
            width=next((n for pattern,n in ((r'\bLDCU?\.128\b',16),(r'\bLDCU?\.64\b',8),
                (r'\bLDCU?\.[US]16\b',2),(r'\bLDCU?\.[US]8\b',1)) if re.search(pattern,line)),4)
            if offset+width>count:raise ValueError('Original constant read exceeds parameter bank')
            live[offset:offset+width]=b'\1'*width;reads.append(dict(line=line_no,offset=offset,bytes=width))
    return live,reads,environment


def decode(inventory,evidence):
    data,tensors,events=fp8_context(inventory,linear_variants=True);root=Path(data['run'])
    source=json.loads((root/'linears/linears.json').read_text());graphs=source_graphs(events,linear_variants=True)
    evidence=Path(evidence);evidence.mkdir(parents=True,exist_ok=False)
    tool=paths['venvs']/'perf-sglang/lib/python3.12/site-packages/triton/backends/nvidia/bin/cuobjdump'
    disassembled={};cases=[];raw=bytearray(struct.pack('<8sI',b'MOSF8B01',0))
    for case in source['cases']:
        graph=next(g for g in graphs if g['phase']==case['template_phase'])
        candidates=[n for n in graph['nodes'] if n.get('name','').startswith('sm89_xmma_gemm_e4m3bf16_e4m3f32_f32_tn_n_')]
        if not candidates:continue
        node=candidates[0];quant=next(n for n in graph['nodes'] if n.get('name')=='_static_quant_fp8')
        reset=next(n['memset'] for n in graph['nodes'] if n['type']==2)
        allocation=reset['allocation']
        if allocation['status'] or not allocation['bytes']:raise ValueError('Original XMMA workspace allocation bounds unavailable')
        if reset['value'] or reset['height']!=1 or reset['span_bytes']!=reset['payload_bytes']:
            raise ValueError('Original XMMA reset requires a different copy-footprint adapter')
        original=packed(node['parameters']);q=packed(quant['parameters']);alloc_base=allocation['base'];workspace=allocation['bytes']
        module=Path(next(n for n in data['launches'] if n.get('function')==node['function'] and n['pid']==graph['pid'] and n['name']==node['name'])['module_paths'][0])
        key=(str(module),node['name'])
        if key not in disassembled:
            sections=elf_sections(module)[0];base,count=bank(sections,node['name']);index=len(disassembled)
            command=[str(tool),'--dump-sass','--function',node['name'],str(module)]
            target=evidence/('%d.sass'%index)
            with target.open('x') as output:result=subprocess.run(command,stdout=output,stderr=subprocess.PIPE,text=True)
            (evidence/('%d.stderr'%index)).write_text(result.stderr)
            if result.returncode:raise RuntimeError('Original cuobjdump failed: '+result.stderr)
            mask,reads,environment=live_fields(target.read_text(),base,count)
            actual=parameter_layout(sections,node['name'])
            disassembled[key]=dict(base=base,count=count,mask=mask,reads=reads,environment=environment,
                command=command,file=str(target),actual=actual,module=str(module),name=node['name'])
        d=disassembled[key]
        if d['count']!=736 or len(original)!=d['count'] or d['actual']!=[(p['index'],p['offset'],p['size']) for p in node['parameters']]:raise ValueError('Original XMMA ELF ABI differs')
        m,n,k=struct.unpack_from('<3I',original,156)
        if case['input']['shape']!=[m,k] or case['output']['shape']!=[m,n]:raise ValueError('Original XMMA shape differs from observed tensors')
        reference=bytearray(a if live else 0 for a,live in zip(original,d['mask']))
        sizes=[m*k,k*n,m*n*2,4,4,workspace];patches=[];views=[];sources={}
        for offset,role in SITES:
            if not all(d['mask'][offset:offset+8]):raise ValueError('Declared XMMA operand is not an original live field')
            address=struct.unpack_from('<Q',original,offset)[0]
            addend=address-alloc_base if role==5 else 0
            if role==5 and not 0<=addend<workspace:raise ValueError('Original XMMA workspace operand lacks the witnessed allocation owner')
            patches.append(PATCH.pack(role,offset,sizes[role],addend))
            if role in (1,3,4):
                names=[t['name'] for t in case['tensors'] if t['address']==address and t['bytes']>=sizes[role]]
                if not names:raise ValueError('Original XMMA model operand has no tensor owner')
                sources[{1:'weight',3:'input_scale',4:'weight_scale'}[role]]=names
        for role,offset in [(0,0),(1,8),(2,48),(3,72),(4,80)]:views.append((struct.unpack_from('<Q',original,offset)[0],sizes[role]))
        views += [(alloc_base,workspace),(0x600000000,reset['span_bytes'])]
        if views[0][0]!=struct.unpack_from('<Q',q,8)[0] or views[3][0]!=struct.unpack_from('<Q',q,16)[0] or views[2][0]!=case['output']['address']:
            raise ValueError('Original FP8 quantization/matrix tensor roles differ')
        if struct.unpack_from('<Q',original,16)[0]!=views[2][0] or struct.unpack_from('<Q',original,392)[0]!=reset['destination']:
            raise ValueError('Original XMMA output/reset ABI differs')
        triton=next(t for t in data['triton'] if t['name']==quant['name'] and t['function']==quant['function'] and t['pid']==graph['pid'])
        quant_module=Path(next(n for n in data['launches'] if n.get('function')==quant['function'] and n['pid']==graph['pid'] and n['name']==quant['name'])['module_paths'][0])
        if parameter_layout(elf_sections(quant_module)[0],quant['name'])!=[(p['index'],p['offset'],p['size']) for p in quant['parameters']]:raise ValueError('Original quantizer ELF ABI differs')
        stride,columns,lo,hi=struct.unpack_from('<4I',q,24)
        qwords=[quant['grid'][0],columns,stride,triton['arguments']['BLOCK'],quant['block'][0],lo,hi]
        quant_input=(struct.unpack_from('<Q',q)[0],case['input']['bytes'])
        clean=bytearray(reference)
        for offset,_ in SITES:clean[offset:offset+8]=bytes(8)
        parameters_at=HEADER.size+len(patches)*PATCH.size
        frame=HEADER.pack(b'MOSF8P01',1,len(clean),len(patches),HEADER.size,parameters_at,parameters_at+len(clean),
            m,n,k,*node['grid'],*node['block'],node['dynamic_shared'],reset['span_bytes'],workspace,reset['destination']-alloc_base)+b''.join(patches)+clean
        raw+=struct.pack('<I',len(frame))+frame+struct.pack('<7I',*qwords)
        for address,size in [*views,quant_input]:raw+=struct.pack('<QQ',address,size)
        raw+=struct.pack('<7I',*quant['grid'],*quant['block'],quant['dynamic_shared'])+q+reference
        cases.append(dict(name=case['name'],sources=sources,shape=[m,n,k],reset=reset,
            module=str(module),entry=node['name'],grid=node['grid'],block=node['block'],shared=node['dynamic_shared'],
            selected_bytes=sum(d['mask']),omitted_bytes=len(original)-sum(d['mask']),patches=[dict(role=role,offset=offset,bytes=size,addend=addend) for role,offset,size,addend in map(PATCH.unpack,patches)]))
    struct.pack_into('<I',raw,8,len(cases))
    report=dict(format='modelos-qwen35-fp8-matrix-v1',inventory=str(Path(inventory).resolve()),cases=cases,
        disassembly=[{k:v for k,v in d.items() if k!='mask'} for d in disassembled.values()],
        boundary='Verified original live parameter bytes and tensor/workspace owners; a retained zero buffer replaces the exact original reset footprint through common Program copies; no native GPU qualification')
    return bytes(raw),report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('inventory',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    raw,report=decode(a.inventory,a.output.with_suffix('.sass'));a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('xb') as f:f.write(raw)
    with a.output.with_suffix('.json').open('x') as f:f.write(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(cases=len(report['cases']),bytes=len(raw),boundary=report['boundary'])))


if __name__=='__main__':main()
