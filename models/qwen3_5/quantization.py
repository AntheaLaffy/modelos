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


def tma_packet(node):
    """Compiler-declared parameter offsets, including the grid-constant hole.

    This is source evidence, not a native launch constructor. The original
    CUtensorMap stays opaque and its actual bytes remain in the observation.
    """
    fields=[(p['index'],p['offset'],p['size']) for p in node['parameters']]
    expected=[(i,i*4,4) for i in range(4)]+[(i,16+(i-4)*8,8) for i in range(4,8)]+[(8,48,4),(9,128,128)]
    if fields!=expected:raise ValueError('Original TMA quantizer has another compiler parameter layout')
    raw=packed(node['parameters'])
    b,m,k,pk=struct.unpack_from('<4I',raw)
    layout=struct.unpack_from('<I',raw,48)[0]
    if b!=1 or m!=2048 or k not in (5120,17408) or pk!=k or layout!=0:
        raise ValueError('Original TMA quantizer needs another witnessed shape/layout')
    x,s,y,sf=struct.unpack_from('<4Q',raw,16)
    # The source make_3d_tma_copy_desc receives the same input pointer. This
    # comparison observes that encoding in the captured opaque descriptor; it
    # does not infer roles by scanning arbitrary parameter words.
    if struct.unpack_from('<Q',raw,128)[0]!=x:
        raise ValueError('Original TMA descriptor and explicit input argument differ')
    return raw,(b,m,k,pk,layout),[(x,b*m*k*2),(s,4 if s else 0),(y,b*m*pk//2),(sf,b*pad(m,128)*pad(pk,64)//16)]


def tma_template(observation):
    """Normalize only the five declared address fields in one source case."""
    if len(observation)!=384:raise ValueError('Truncated original TMA quantization case')
    b,m,k,pk,layout,*launch=struct.unpack_from('<16I',observation)
    if (b,m,pk,layout)!=(1,2048,k,0) or k not in (5120,17408) or launch[7:]!=[256,180,128,128]:
        raise ValueError('Another original TMA quantization ABI/geometry')
    grid,block,shared=launch[:3],launch[3:6],launch[6]
    if grid!=[128,1,1] or block!=[288,1,1] or shared!=66560:raise ValueError('Another original TMA quantization launch')
    packet=bytearray(observation[128:])
    if struct.unpack_from('<4I',packet)!=(1,m,k,pk) or struct.unpack_from('<I',packet,48)[0]!=0 or packet[52:128]!=bytes(76):
        raise ValueError('Original TMA packet geometry/alignment differs')
    for role,at in enumerate((16,24,32,40)):
        address,size=struct.unpack_from('<QQ',observation,64+role*16)
        if struct.unpack_from('<Q',packet,at)[0]!=address:raise ValueError('Original TMA argument/view identity differs')
        expected=(m*k*2,4,m*k//2,m*k//16)[role]
        if size!=expected:raise ValueError('Original TMA tensor span differs')
        packet[at:at+8]=bytes(8)
    source_input=struct.unpack_from('<Q',observation,64)[0]
    if struct.unpack_from('<Q',packet,128)[0]!=source_input:raise ValueError('Original TMA descriptor/input identity differs')
    packet[128:136]=bytes(8)
    return struct.pack('<8s14I',b'MOSTMQ01',1,320,m,k,pk,shared,*grid,*block,256,1)+packet


def decode_tma(inventory,fp4_bindings):
    data,tensors,events=fp8_context(inventory,linear_variants=True)
    owners=json.loads((Path(data['run'])/'linears/linears.json').read_text())['cases']
    gems=json.loads(Path(fp4_bindings).read_text())['cases']
    graphs=source_graphs(events,linear_variants=True)
    nodes=[(g['pid'],g['phase'],n) for g in graphs for n in g['nodes']]
    positions=[i for i,(_,_,n) in enumerate(nodes) if 'MainloopSm120TmaWarpSpecializedBlockScaled' in n.get('name','')]
    if len(positions)!=len(gems):raise ValueError('FP4 operand bank belongs to another graph')
    indexed=list(zip(positions,gems));raw=bytearray(struct.pack('<8sI',b'MOSTMQB1',0));reports=[]
    for at,(pid,phase,node) in enumerate(nodes):
        name=node.get('name','')
        if 'quantize_with_block_size_tma' not in name:continue
        signature=subprocess.check_output(['c++filt',name],text=True).strip()
        expected=['(tensorrt_llm::BlockScaleQuantizationType)0','__nv_bfloat16','16',*['false']*4,'std::integral_constant<bool, false>']
        if arguments(signature,'quantize_with_block_size_tma')!=expected:
            raise ValueError('Original TMA quantizer has another source specialization')
        packet,shape,views=tma_packet(node);b,m,k,pk,layout=shape
        position,gem=next((i,g) for i,g in indexed if i>at)
        if nodes[position][:2]!=(pid,phase):raise ValueError('Original TMA quantizer has no following GEMM in its own graph')
        owner=next(c for c in owners if c['template_phase']==phase)
        if owner['input']['address']!=views[0][0] or owner['input']['shape']!=[m,k] or owner['input']['stride']!=[k,1]:
            raise ValueError('Original TMA input differs from its loaded linear input view')
        if (gem['patches'][0]['source_address'],gem['patches'][2]['source_address'],gem['inner'],gem['rows'])!=(views[2][0],views[3][0],pk,b*m):
            raise ValueError('Original TMA outputs differ from following GEMM operands')
        scales=sorted({t['name'] for t in tensors['tensors'] if t['address']==views[1][0] and t['bytes']>=4})
        if views[1][0] and not scales:raise ValueError('Original TMA input scale has no exported tensor owner')
        launch=next(r for r in data['launches'] if (r.get('function'),r['pid'],r['name'])==(node['function'],pid,name) and r['parameters'])
        if len(launch['module_paths'])!=1:raise ValueError('Original TMA quantizer module identity is unresolved')
        module=Path(launch['module_paths'][0]);sections=elf_sections(module)[0]
        if parameter_layout(sections,name)!=[(p['index'],p['offset'],p['size']) for p in node['parameters']]:
            raise ValueError('Original TMA quantizer ELF and graph ABI differ')
        frame=struct.pack('<16I',b,m,k,pk,layout,*node['grid'],*node['block'],node['dynamic_shared'],len(packet),180,128,128)
        frame+=b''.join(struct.pack('<QQ',a,n) for a,n in views)+packet
        raw+=struct.pack('<I',len(frame))+frame
        reports.append(dict(name=name,module=str(module),phase=phase,linear=owner['name'],input=owner['input'],shape=list(shape),
            grid=node['grid'],block=node['block'],shared=node['dynamic_shared'],parameter_bytes=len(packet),semantic_bytes=180,
            fields=[dict(index=p['index'],offset=p['offset'],bytes=p['size']) for p in node['parameters']],
            hole=dict(offset=52,bytes=76,normalization='zero-filled by explicit parameter offsets'),
            views=[dict(address=a,bytes=n) for a,n in views],scale_sources=scales,gemm_sources=gem['sources'],
            source_tensor_map=dict(rank=3,dtype='BF16',dimensions=[64,b*m,(k+63)//64],strides_bytes=[k*2,128],
                                  tile=[64,16,8],element_strides=[1,1,1],swizzle_bytes=128),
            native_binding='exact-shape template construction available; physical execution remains unqualified'))
    if not reports:raise ValueError('No original replayed TMA quantizer')
    struct.pack_into('<I',raw,8,len(reports))
    return bytes(raw),dict(format='modelos-qwen35-tma-quantization-source-v1',inventory=str(Path(inventory).resolve()),cases=reports,
        boundary='Actual compiler ABI, original source geometry, loaded scale owners and output-to-GEMM joins only. No Image publication, GPU numerical comparison or request timing from source extraction')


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
    p.add_argument('--linear-variants',action='store_true')
    p.add_argument('--tma',action='store_true',help='Record the original large-row TMA ABI as source evidence only')
    a=p.parse_args()
    raw,report=(decode_tma(a.inventory,a.fp4_bindings) if a.tma else
                decode(a.inventory,a.fp4_bindings,linear_variants=a.linear_variants))
    a.output.write_bytes(raw);a.output.with_suffix('.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(cases=len(report['cases']),bytes=len(raw),kinds=report.get('kinds'),boundary=report['boundary'])))


if __name__=='__main__':main()
