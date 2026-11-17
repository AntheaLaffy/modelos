# SPDX-License-Identifier: MIT
"""Decode completed original strided QKV helper graphs, including both L2s.

A completed per-shape observation is usable while unrelated source variants
still compile. Its source manifest's overall completion remains explicit.
"""
import argparse
import json
from pathlib import Path
import struct
from kernels.capture.recording.inventory import elf_sections,parameter_layout,rows
from models.qwen3_5.capture import packed
from models.qwen3_5.prefill import extent,require,observed

NAME='gdn_prefill_qkv_prepare_kernel'
def facts(a):return [a[k] for k in ('H_QK','H_V','D','BT','BD','q_stride_d','k_stride_d','v_stride_d')]

def decode(root,counts=None):
    root=Path(root);manifest=json.loads((root/'linears/prefill.json').read_text())
    triton=rows(root,'triton-*.jsonl');graphs=rows(root,'graphs-*.jsonl');cases=[];modules=[]
    for case in manifest['qkv']:
        if counts is not None and case['rows'] not in counts:continue
        graph=observed(graphs,lambda g:g['event']=='graph_nodes' and g['phase']==case['template_phase'],case['template_phase'])
        for repeat in range(2):
            observed(graphs,lambda g:g['event']=='graph_replay' and g['pid']==graph['pid'] and g['executable']==graph['executable']
                     and g['phase']==case['template_phase'].removesuffix('-template')+f'-R{repeat}','completed original QKV replay')
        nodes=[n for n in graph['nodes'] if n['type']==0]
        if len(nodes)!=3:raise ValueError('Original QKV helper graph has a different kernel count')
        node=observed(nodes,lambda n:n['name']==NAME,NAME)
        source=observed(triton,lambda t:t['pid']==graph['pid'] and t['function']==node['function'] and t['name']==NAME,NAME+'/logical')
        a=source['arguments'];require(a,q_stride_d=1,k_stride_d=1,v_stride_d=1)
        raw=packed(node['parameters']);inputs=case['inputs'];outputs=case['outputs'];t=case['rows']
        kh,vh,d=a['H_QK'],a['H_V'],a['D']
        require(a,BD=1<<(d-1).bit_length())
        if len(raw)!=96 or raw[76:]!=bytes(20) or struct.unpack_from('<I',raw,72)[0]!=t:raise ValueError('Original QKV runtime extent/scratch differs')
        views=[];strides=[];norms=[]
        for i,(name,heads) in enumerate((('q',kh),('k',kh),('v',vh))):
            view=inputs[i];shape=[t,heads,d];stride=view['stride']
            if view['shape']!=shape or stride[2]!=1 or view['dtype']!='torch.bfloat16':raise ValueError('Original strided QKV input geometry differs: '+name)
            if struct.unpack_from('<Q',raw,i*8)[0]!=view['address']:raise ValueError('Original QKV graph input has another tensor owner: '+name)
            if list(struct.unpack_from('<2I',raw,48+i*8))!=stride[:2]:raise ValueError('Original QKV graph stride differs: '+name)
            expected=extent(dict(shape=shape,stride=stride,dtype=view['dtype']))
            if view['bytes']!=expected:raise ValueError('Original QKV input view span differs: '+name)
            views.append([view['address'],expected]);strides.extend(stride[:2])
        for i,heads in enumerate((kh,kh,vh)):
            address=struct.unpack_from('<Q',raw,24+i*8)[0];size=t*heads*d*2;views.append([address,size])
            if i<2:
                norm=observed(nodes,lambda n:n['name']=='l2norm_fwd_kernel' and struct.unpack_from('<Q',packed(n['parameters']),0)[0]==address,'original Q/K L2 tensor flow')
                p=packed(norm['parameters'])
                if len(p)!=40 or p[24:]!=bytes(16) or struct.unpack_from('<Q',p,8)[0]!=outputs[i]['address'] or struct.unpack_from('<I',p,20)[0]!=t*kh:
                    raise ValueError('Original Q/K L2 output or row count differs')
                norms.append(norm)
            elif address!=outputs[i]['address']:raise ValueError('Original dense V output has another owner')
            if outputs[i]['shape']!=[t,heads,d] or outputs[i]['stride']!=[heads*d,d,1] or outputs[i]['bytes']!=size:raise ValueError('Original normalized/dense QKV output geometry differs')
        for n in [node,*norms]:
            identity=n.get('triton') or {}
            if identity.get('load_events')!=1:raise ValueError('Original QKV entry lacks exact module-loaded identity')
            module=root/f"module-{graph['pid']}-{identity['module_id']}.cubin"
            abi=parameter_layout(elf_sections(module)[0],n['name'])
            if abi!=[(p['index'],p['offset'],p['size']) for p in n['parameters']]:raise ValueError('Original QKV graph/ELF parameter layout differs')
            modules.append(dict(module=str(module),name=n['name'],parameter_bytes=len(packed(n['parameters'])),abi=abi))
        cases.append(dict(tokens=t,spec=[kh,vh,d,a['BT'],node['block'][0],node['dynamic_shared']],strides=strides,views=views,
                          grid=node['grid'],block=node['block'],shared=node['dynamic_shared'],parameters=raw.hex(),
                          norms=norms,phase=case['template_phase'],source=facts(a),repeat_mismatches=case['repeat_mismatches'],original_dense_mismatches=case['original_dense_mismatches']))
    if not cases or counts is not None and {c['tokens'] for c in cases}!=set(counts):raise ValueError('Missing completed original QKV source shapes')
    raw=bytearray(struct.pack('<8sI',b'MOSQKV01',len(cases)))
    for c in cases:
        raw+=struct.pack('<13I',c['tokens'],*c['spec'],*c['strides'])
        for address,size in c['views']:raw+=struct.pack('<QQ',address,size)
        params=bytes.fromhex(c['parameters']);raw+=struct.pack('<8I',*c['grid'],*c['block'],c['shared'],len(params))+params
    return bytes(raw),dict(format='modelos-qwen35-qkv-source-v1',run=str(root),source_complete=manifest['complete'],cases=cases,modules=modules,
        boundary='Completed per-shape original helper graph with both original Q/K L2 pointer flows and exact module/ELF metadata; whole source extraction completion is separate. No native GPU execution, whole-model equivalence or timing')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--rows',type=int,nargs='+');p.add_argument('--modules',type=Path);a=p.parse_args()
    raw,report=decode(a.root,a.rows);a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('xb') as f:f.write(raw)
    with a.output.with_suffix('.json').open('x') as f:json.dump(report,f,indent=2)
    if a.modules:
        with a.modules.open('x') as f:
            for m in report['modules']:f.write('\t'.join((m['module'],m['name'],str(m['parameter_bytes']),';'.join('%d,%d,%d'%tuple(v) for v in m['abi'])))+'\n')
    print(json.dumps(dict(cases=len(report['cases']),bytes=len(raw),source_complete=report['source_complete'],boundary=report['boundary'])))
if __name__=='__main__':main()
