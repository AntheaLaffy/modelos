# SPDX-License-Identifier: MIT
"""Bind original NVFP4 TMA operands using source-defined CUTLASS member layouts."""
import argparse
import functools
import json
from pathlib import Path
import struct
import subprocess

from models.qwen3_5.capture import fp8_context,packed,source_graphs
from kernels.capture.recording.inventory import elf_sections, parameter_layout

HEADER=struct.Struct('<8s20I')
PATCH=struct.Struct('<IIQ')
DESCRIPTORS=('descriptor_a','descriptor_b','descriptor_sfa','descriptor_sfb','descriptor_d')
ALPHA='epilogue.thread.op_2.op_0.scalar_ptrs'
BETA='epilogue.thread.op_0.scalar_ptrs'


def arguments(text,name):
    start=text.index(name+'<')+len(name)+1
    depth=0;parts=[];at=start
    for i in range(start,len(text)):
        if text[i]=='<':depth+=1
        elif text[i]=='>':
            if depth==0:
                parts.append(text[at:i].strip());return parts
            depth-=1
        elif text[i]==',' and depth==0:
            parts.append(text[at:i].strip());at=i+1
    raise ValueError('Incomplete original C++ type: '+name)


@functools.cache
def specialization(name):
    # The default demangler recursion limit is too small for these types.
    text=subprocess.check_output(['c++filt','--no-recurse-limit',name],text=True).strip()
    main=arguments(text,'cutlass::gemm::collective::CollectiveMma')
    tile=[int(arguments(x,'cute::C')[0]) for x in arguments(main[1],'cute::tuple')]
    stages=int(arguments(main[0],'cutlass::gemm::MainloopSm120TmaWarpSpecializedBlockScaled')[0])
    epi=arguments(text,'cutlass::epilogue::collective::CollectiveEpilogue')
    stride=arguments(epi[4],'cute::tuple')
    if epi[3]!='void':raise ValueError('Original blockscaled entry has an unsupported source-C operand')
    if 'cutlass::gemm::StaticPersistentScheduler' not in text:raise ValueError('Original blockscaled entry has another scheduler')
    return tile,stride[0].replace(' ','')=='cute::C<1>',stages


def ranges(layout):
    # Only actual primitive members are copied. Parent structs include host
    # padding and empty CUTE types and cannot be copied as live byte ranges.
    names=['mode','problem_shape','mainloop.tma_transaction_bytes','mainloop.tma_transaction_bytes_mk',
           'mainloop.tma_transaction_bytes_nk','epilogue.tma_transaction_bytes']
    names += [name for name in layout if name.startswith('hw_info.') or name.startswith('scheduler.')]
    names += [name for name in layout if name.startswith('epilogue.thread.op_')]
    selected=[layout[name] for name in [*names,*DESCRIPTORS]]+layout['dynamic_fields']
    mask=bytearray(layout['parameter_bytes'])
    for row in selected:
        at,n=row['offset'],row['bytes']
        if at<0 or n<=0 or at+n>len(mask):raise ValueError('Original member layout exceeds its parameter object')
        mask[at:at+n]=b'\1'*n
    result=[];start=None
    for i,live in enumerate([*mask,0]):
        if live and start is None:start=i
        elif not live and start is not None:result.append((start,i-start));start=None
    return result


def decode(inventory,layouts,*,linear_variants=False):
    data,tensors,events=fp8_context(inventory,linear_variants=linear_variants)
    schema=json.loads(Path(layouts).read_text())
    if schema['format']!='modelos-blockscaled-layouts-v1':raise ValueError('Actual original variant layouts are required')
    graphs=source_graphs(events,linear_variants=linear_variants)
    nodes=[(g['pid'],n) for g in graphs for n in g['nodes'] if 'MainloopSm120TmaWarpSpecializedBlockScaled' in n.get('name','')]
    frames=[];reports=[]
    for pid,node in nodes:
        tile,swap,stages=specialization(node['name'])
        layout=next(row for row in schema['layouts'] if row['tile']==tile and row['swap_ab']==swap)
        original=packed(node['parameters'])
        if len(original)!=layout['parameter_bytes']:raise ValueError('Original NVFP4 entry extent differs from source type')
        live=ranges(layout);reference=bytearray(len(original))
        for at,n in live:reference[at:at+n]=original[at:at+n]
        m,n,k,batch=struct.unpack_from('<4I',original,layout['problem_shape']['offset'])
        rows,columns=(n,m) if swap else (m,n)
        if batch!=1:raise ValueError('Source projection uses another batch dimension')
        # Physical FP4 matrices have two values per byte. SF storage uses the
        # original 128-row x4-column swizzle atom, independent of M/N tiling.
        sizes=[rows*k//2,columns*k//2,((rows+127)//128*128)*((k//16+3)//4*4),
               ((columns+127)//128*128)*((k//16+3)//4*4),4,rows*columns*2]
        fields=['descriptor_b','descriptor_a','descriptor_sfb','descriptor_sfa',ALPHA,'descriptor_d'] if swap else [
                'descriptor_a','descriptor_b','descriptor_sfa','descriptor_sfb',ALPHA,'descriptor_d']
        patches=[];views=[];sources={}
        for role,(field,size) in enumerate(zip(fields,sizes)):
            at=layout[field]['offset'];address=struct.unpack_from('<Q',original,at)[0]
            patches.append(PATCH.pack(role,at,size));views.append((address,size))
            if role in (1,3,4):
                matched=[t['name'] for t in tensors['tensors'] if t['address']==address and t['bytes']>=size]
                if not matched:raise ValueError('Original NVFP4 model operand has no loaded tensor owner: '+str(role))
                sources[{1:'weight',3:'weight_scale',4:'alpha'}[role]]=matched
        if struct.unpack_from('<Q',original,layout[BETA]['offset'])[0]:raise ValueError('Source-C-free entry carries a beta pointer')
        clean=bytearray(reference)
        for patch in patches:
            _,at,_=PATCH.unpack(patch);clean[at:at+8]=bytes(8)
        # StaticPersistent's device operator never reads Params.workspace;
        # that member and the source-C TMA object are omitted from live data.
        patch_at=HEADER.size;parameters_at=patch_at+len(patches)*PATCH.size;total=parameters_at+len(clean)
        frame=HEADER.pack(b'MOSFP4P1',1,len(clean),len(patches),patch_at,parameters_at,total,rows,columns,k,
                          *tile,int(swap),*node['grid'],*node['block'],node['dynamic_shared'])+b''.join(patches)+clean
        source=next(r for r in data['launches'] if r.get('function')==node['function'] and r['pid']==pid and r['name']==node['name'] and r['parameters'])
        module=Path(source['module_paths'][0])
        actual=parameter_layout(elf_sections(module)[0],node['name'])
        if actual!=[(p['index'],p['offset'],p['size']) for p in node['parameters']]:raise ValueError('Original blockscaled ELF ABI differs from graph node')
        frames.append((frame,views,bytes(reference)))
        reports.append(dict(name=node['name'],module=str(module),tile=tile,swap_ab=swap,source_stages=stages,
                            compiled_stages=layout['stages'],source_shared=node['dynamic_shared'],compiled_shared=layout['shared_bytes'],
                            rows=rows,columns=columns,inner=k,sources=sources,live_ranges=live,
                            selected_bytes=sum(n for _,n in live),omitted_bytes=len(original)-sum(n for _,n in live),
                            patches=[dict(role=r,offset=at,bytes=size,source_address=views[r][0]) for r,at,size in map(PATCH.unpack,patches)]))
    raw=bytearray(struct.pack('<8sI',b'MOSFP4B1',len(frames)))
    for frame,views,reference in frames:
        raw+=struct.pack('<I',len(frame))+frame
        for address,size in views:raw+=struct.pack('<QQ',address,size)
        raw+=struct.pack('<I',len(reference))+reference
    return bytes(raw),dict(format='modelos-qwen35-fp4-bindings-v1',inventory=str(Path(inventory).resolve()),
                           layouts=str(Path(layouts).resolve()),cases=reports,
                           boundary='Source-defined live member bytes and explicit original TMA/alpha operand bindings; host padding, unused source-C/workspace data and captured addresses removed from runtime templates; no native inference')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('inventory',type=Path)
    p.add_argument('--layouts',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--linear-variants',action='store_true',help='Use post-load linear graph and tensor identities instead of a serving replay')
    a=p.parse_args();raw,report=decode(a.inventory,a.layouts,linear_variants=a.linear_variants);a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_bytes(raw);a.output.with_suffix('.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(cases=len(report['cases']),bytes=len(raw),boundary=report['boundary'])))


if __name__=='__main__':main()
