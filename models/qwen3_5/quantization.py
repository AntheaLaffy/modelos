# SPDX-License-Identifier: MIT
"""Join original NVFP4 quantization calls to transformed scales and GEMMs."""
import argparse
from collections import Counter
import json
from pathlib import Path
import struct
import subprocess
from models.qwen3_5.capture import fp8_context,packed,source_graphs
from models.qwen3_5.blockscaled import arguments
from kernels.capture.recording.inventory import elf_sections,parameter_layout


def pad(n,a):return (n+a-1)//a*a


def decode(inventory,fp4_bindings,*,linear_variants=False):
    data,tensors,events=fp8_context(inventory,linear_variants=linear_variants)
    gems=json.loads(Path(fp4_bindings).read_text())['cases']
    graphs=source_graphs(events,linear_variants=linear_variants)
    nodes=[(g['pid'],n) for g in graphs for n in g['nodes']]
    graph=dict(nodes=[n for _,n in nodes])
    gem_positions=[i for i,n in enumerate(graph['nodes']) if 'MainloopSm120TmaWarpSpecializedBlockScaled' in n.get('name','')]
    if len(gem_positions)!=len(gems):raise ValueError('FP4 operand bank belongs to another graph')
    indexed_gems=list(zip(gem_positions,gems))
    raw=bytearray(struct.pack('<8sI',b'MOSFP4Q1',0));reports=[]
    for index,(pid,node) in enumerate(nodes):
        name=node.get('name','')
        if 'quantize_with_block_size' in name:kind=0
        elif 'cvt_fp16_to_fp4_expert' in name:kind=1
        else:continue
        signature=subprocess.check_output(['c++filt',name],text=True).strip()
        # These are the witnessed BF16/E4M3, no row-wise/inverse/4over6
        # specializations. Another source type needs its own declared ABI.
        args=arguments(signature,'quantize_with_block_size' if kind==0 else 'cvt_fp16_to_fp4_expert')
        expected=['(tensorrt_llm::BlockScaleQuantizationType)0','__nv_bfloat16','16',*['false']*4,'std::integral_constant<bool, false>'] if kind==0 else ['__nv_bfloat16','false','false','std::integral_constant<bool, false>']
        if args!=expected:raise ValueError('Original quantization entry uses another specialization: '+signature)
        original=packed(node['parameters'])
        if kind==0:
            b,m,k,pk=struct.unpack_from('<4I',original);layout=struct.unpack_from('<I',original,48)[0]
            x,s,y,sf=struct.unpack_from('<4Q',original,16);mask=0;silu=0;e=1
            sm={0:pad(m,128),1:pad(m,8),2:m}[layout];sk=pk//16 if layout==2 else pad(pk,64)//16
            sizes=[b*m*k*2,4,b*m*pk//2,b*sm*sk,0]
        else:
            m,k=struct.unpack_from('<2I',original);b=1;pk=k;layout=0
            x,s,y,sf,mask=struct.unpack_from('<5Q',original,8);silu=original[48];e=struct.unpack_from('<I',original,52)[0]
            sizes=[m*k*(4 if silu else 2),4*e,m*k//2,e*pad(m//e,128)*pad(k,64)//16,4*e if mask else 0]
        if not s:sizes[1]=0
        views=list(zip([x,s,y,sf,mask],sizes))
        scales=[t['name'] for t in tensors['tensors'] if t['address']==s and t['bytes']>=sizes[1]] if s else []
        if s and not scales:raise ValueError('Original FP4 input scale has no exported tensor owner')
        gem=next(g for at,g in indexed_gems if at>index)
        if not (gem['patches'][0]['source_address']==y and gem['patches'][2]['source_address']==sf
                and gem['inner']==pk and gem['rows']==b*m):raise ValueError('Original quantized outputs differ from following GEMM operands')
        launch=next(r for r in data['launches'] if r.get('function')==node['function'] and r['pid']==pid and r['name']==name and r['parameters'])
        module=Path(launch['module_paths'][0]);actual=parameter_layout(elf_sections(module)[0],name)
        if actual!=[(p['index'],p['offset'],p['size']) for p in node['parameters']]:raise ValueError('Original FP4 quantization ELF ABI differs')
        frame=struct.pack('<16I',kind,b,m,k,pk,layout,silu,e,*node['grid'],*node['block'],node['dynamic_shared'],len(original))
        for address,size in views:frame+=struct.pack('<QQ',address,size)
        frame+=original;raw+=struct.pack('<I',len(frame))+frame
        reports.append(dict(name=name,module=str(module),kind=kind,signature=signature,batches=b,rows=m,columns=k,
                            scale_sources=scales,gemm_sources=gem['sources'],grid=node['grid'],block=node['block'],
                            shared=node['dynamic_shared'],parameter_bytes=len(original),views=[dict(address=a,bytes=n) for a,n in views],
                            mask_initialization='one int32 rows/experts per expert for dense execution' if mask else None))
    struct.pack_into('<I',raw,8,len(reports))
    return bytes(raw),dict(format='modelos-qwen35-fp4-quantization-v1',inventory=str(Path(inventory).resolve()),
                           cases=reports,kinds=dict(Counter(row['kind'] for row in reports)),
                           boundary='Original BF16/E4M3 quantization and fused SiLU/mul call construction, original scale owners and output-to-GEMM joins; no native inference')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('inventory',type=Path)
    p.add_argument('--fp4-bindings',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--linear-variants',action='store_true');a=p.parse_args()
    raw,report=decode(a.inventory,a.fp4_bindings,linear_variants=a.linear_variants)
    a.output.write_bytes(raw);a.output.with_suffix('.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(cases=len(report['cases']),bytes=len(raw),kinds=report['kinds'],boundary=report['boundary'])))


if __name__=='__main__':main()
