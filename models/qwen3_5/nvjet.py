# SPDX-License-Identifier: MIT
"""Original nvjet SM120 TMA frames, with explicit tensor roles and SASS evidence.

No kernel generation or CUDA initialization. Source shape templates stay exact;
the observer never guesses pointer roles from arbitrary parameter words.
"""
import argparse,json,re,struct,subprocess
from pathlib import Path
from models.qwen3_5.capture import fp8_context,source_graphs,packed
from models.qwen3_5.fp8_matrix import bank
from kernels.capture.recording.inventory import elf_sections,parameter_layout
from tools.paths import paths

HEADER=struct.Struct('<8s14I')
POINTERS=((0,72),(0,192),(1,64),(1,128),(2,80),(2,88),(3,584),(4,592))

def instructions(text):
    return [(int(m[1],16),m[2].strip()) for line in text.splitlines() if (m:=re.match(r'\s*/\*([0-9a-f]+)\*/\s*(.*?);',line))]

def evidence(text):
    code=instructions(text)
    # C0[0x580]'s uniform workspace load is dead in these original entries:
    # UR6 is next overwritten from the K-loop index before any TMA instruction.
    # Remaining uniform operations before that point use explicit scalar/pair
    # registers; neither an indirect access nor a register group consumes UR6.
    load=next(i for i,(_,op) in enumerate(code) if op=='LDCU UR6, c[0x0][0x580]')
    next_use=next((at,op) for at,op in code[load+1:] if re.search(r'\bUR6\b',op))
    if next_use[1]!='UMOV UR6, UR11':raise ValueError('Original nvjet workspace register has another consumer')
    tma=next(i for i,(_,op) in enumerate(code) if 'UTMALDG.3D' in op)
    prefix=[op for _,op in code[:tma]]
    if 'LDCU.64 UR18, c[0x0][0x110]' not in prefix or 'UIADD3.64 UR18, UPT, UPT, UR18, 0x400, URZ' not in prefix:
        raise ValueError('Original nvjet requires another inline TMA address adapter')
    # IMAD.SHL with multiplier0x4 is lane*4 bytes, not a four-bit shift.
    # R7 is SR_TID.X &31, so each indirect LDC reads a 32-word table.
    for op in ('LOP3.LUT R7, R7, 0x1f, RZ, 0xc0, !PT','IMAD.SHL R2, R7, 0x4, RZ','LDC R2, c[0x0][R2+0x480]',
               'IMAD.SHL R4, R7, 0x4, RZ','LDC R4, c[0x0][R4+0x500]'):
        if op not in prefix:raise ValueError('Original nvjet uses another lane-table address recipe')
    literal=[];indirect=[]
    for at,op in code:
        for expression in re.findall(r'c\[0x0\]\[([^]]+)\]',op):
            (literal if expression.startswith('0x') else indirect).append(dict(pc=at,instruction=op,operand=expression))
    return dict(constant0_base=dict(offset=0x110,bytes=8,descriptor_bank_offsets=[0x400,0x440],
                    boundary='Required self/mirror address inferred from actual load/add/UTMALDG flow; original driver header value was not captured'),
                unused_workspace=dict(parameter_offset=512,load_pc=code[load][0],next_register_write=next_use),
                lane_tables=[dict(parameter_offset=256,words=32),dict(parameter_offset=384,words=32)],literal=literal,indirect=indirect)

def decode(inventory,directory):
    data,_,events=fp8_context(inventory,linear_variants=True);root=Path(data['run'])
    source=json.loads((root/'linears/linears.json').read_text());graphs=source_graphs(events,linear_variants=True)
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
    tool=paths['venvs']/'perf-sglang/lib/python3.12/site-packages/triton/backends/nvidia/bin/cuobjdump'
    cache={};cases=[];frames=[]
    for case in source['cases']:
        graph=next(g for g in graphs if g['phase']==case['template_phase'])
        candidates=[n for n in graph['nodes'] if n.get('name','').startswith('nvjet_sm120_qqtst_')]
        if not candidates:continue
        if len(candidates)!=1:raise ValueError('Original projection contains multiple nvjet matrix entries')
        node=candidates[0];quant=next(n for n in graph['nodes'] if n.get('name')=='_static_quant_fp8')
        launch=next(n for n in data['launches'] if (n.get('function'),n['pid'],n['name'])==(node['function'],graph['pid'],node['name']))
        if len(launch['module_paths'])!=1:raise ValueError('Original nvjet module identity is unresolved')
        module=Path(launch['module_paths'][0]);key=(str(module),node['name'])
        if key not in cache:
            i=len(cache);sections=elf_sections(module)[0];base,count=bank(sections,node['name'])
            command=[str(tool),'--dump-sass','--function',node['name'],str(module)]
            with (directory/f'{i}.sass').open('x') as out:p=subprocess.run(command,stdout=out,stderr=subprocess.PIPE,text=True)
            (directory/f'{i}.stderr').write_text(p.stderr)
            if p.returncode:raise RuntimeError('Original nvjet cuobjdump failed: '+p.stderr)
            cache[key]=dict(base=base,count=count,abi=parameter_layout(sections,node['name']),command=command,sass=str(directory/f'{i}.sass'),flow=evidence((directory/f'{i}.sass').read_text()))
        e=cache[key];original=packed(node['parameters']);q=packed(quant['parameters'])
        if (e['base'],e['count'],len(original))!=(896,640,640) or e['abi']!=[(p['index'],p['offset'],p['size']) for p in node['parameters']]:raise ValueError('Original nvjet ELF parameter extent differs')
        n,m,k=struct.unpack_from('<3I',original,48)
        if case['input']['shape']!=[m,k] or case['output']['shape']!=[m,n]:raise ValueError('Original nvjet model shape differs')
        if original[8:24]!=bytes(16) or struct.unpack_from('<2f',original,24)!=(1.,0.):raise ValueError('Original nvjet uses another scalar pointer/alpha/beta convention')
        if struct.unpack_from('<2I',original,160)!=(k-1,n-1) or struct.unpack_from('<2I',original,224)!=(k-1,m-1):raise ValueError('Original nvjet inline TMA geometry differs')
        u64=lambda at:struct.unpack_from('<Q',original,at)[0]
        views=[(u64(192),m*k),(u64(128),n*k),(u64(88),m*n*2),(u64(584),4),(u64(592),4)]
        if u64(64)!=views[1][0] or u64(72)!=views[0][0] or u64(80)!=views[2][0] or views[2][0]!=case['output']['address']:
            raise ValueError('Original nvjet direct/descriptor tensor owners differ')
        if struct.unpack_from('<3Q',q)!=tuple([case['input']['address'],views[0][0],views[4][0]]):raise ValueError('Original nvjet quantizer tensor flow differs')
        names={}
        for role in (1,3,4):
            matched=[t['name'] for t in case['tensors'] if t['address']==views[role][0] and t['bytes']>=views[role][1]]
            if not matched:raise ValueError('Original nvjet weight/scale has no loaded tensor owner')
            names[{1:'weight',3:'weight_scale',4:'input_scale'}[role]]=matched
        # Header, two hardware 64-byte TMA descriptors and the two lane-layout
        # tables are semantic data. Unused suffix/padding and the dead workspace
        # load are zero. All direct/descriptor tensor addresses are fresh roles.
        reference=bytearray(640);reference[:512]=original[:512];reference[560:576]=original[560:576]
        for _,at in POINTERS:reference[at:at+8]=bytes(8)
        header=HEADER.pack(b'MOSNVJ01',1,704,m,n,k,node['dynamic_shared'],*node['grid'],*node['block'],640,1)
        frame=header+reference;frames.append((frame,views,original))
        cases.append(dict(shape=[m,n,k],module=str(module),entry=node['name'],phase=graph['phase'],sources=names,
            grid=node['grid'],block=node['block'],shared=node['dynamic_shared'],flow=e['flow'],sass=e['sass'],
            prototype_bytes=len(frame),parameter_bytes=640,cleared_unused_workspace=u64(512),pointers=[dict(role=role,offset=at) for role,at in POINTERS]))
    if not frames:raise ValueError('No original nvjet projection graphs')
    raw=bytearray(struct.pack('<8sI',b'MOSNVJB1',len(frames)))
    for frame,views,original in frames:
        raw+=struct.pack('<I',len(frame))+frame
        for address,size in views:raw+=struct.pack('<QQ',address,size)
        raw+=original
    report=dict(format='modelos-qwen35-nvjet-source-v1',inventory=str(inventory),cases=cases,
        boundary='Explicit original shape/TMA/tensor flow and SASS-derived constant0-base requirement. Source workspace uniform load is dead; padding/addresses removed from prototypes. No native upload, GPU numerical comparison or whole-model/timing qualification')
    (directory/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    return bytes(raw),report

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('inventory',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.parent.mkdir(parents=True,exist_ok=True)
    raw,report=decode(a.inventory,a.output.with_suffix('.sass'))
    with a.output.open('xb') as f:f.write(raw)
    with a.output.with_suffix('.json').open('x') as f:json.dump(report,f,indent=2)
    print(json.dumps(dict(cases=len(report['cases']),bytes=len(raw),boundary=report['boundary'])))
if __name__=='__main__':main()
