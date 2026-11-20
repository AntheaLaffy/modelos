# SPDX-License-Identifier: MIT
"""Extract the original MTP BF16 calls for the existing native factories."""
import argparse
import json
from pathlib import Path
from models.qwen3_5.capture import fp8_context
from models.qwen3_5.gate import decode_graphs

WEIGHTS={"fc.weight","layers.0.self_attn.qkv_proj.weight","layers.0.self_attn.o_proj.weight",
         "layers.0.mlp.gate_up_proj.weight","layers.0.mlp.down_proj.weight"}


def decode(inventory):
    data,tensors,events=fp8_context(inventory)
    if not tensors.get('complete') or not tensors.get('model','').endswith('.Qwen3_5MultiTokenPredictor'):
        raise ValueError('Original post-load Qwen3.5 MTP tensor storage required')
    snapshots={};graphs={}
    for event in events:
        key=event['pid'],event.get('executable')
        if event['event']=='graph_nodes':snapshots[key]=event
        elif event['event']=='graph_replay' and event['phase'].startswith('production-'):
            graphs[key]=snapshots[key]
    # Prefill uses eager original calls outside the padded decode graphs.
    for path in Path(data['run']).glob('cupti-*.jsonl'):
        nodes=[]
        for line in path.open():
            row=json.loads(line)
            if row.get('event')=='launch'and row.get('phase','').startswith('production-')and row.get('parameters'):nodes.append(row)
        if nodes:graphs[('eager',path.name)]=dict(pid=int(path.stem.split('-')[1]),nodes=nodes)
    raw,report=decode_graphs(inventory,data,tensors,graphs.values(),WEIGHTS)
    found={name for case in report['cases'] for name in case['weight_names']}
    if found!=WEIGHTS:raise ValueError('Missing actual replayed MTP projections: '+str(WEIGHTS-found))
    report['format']='modelos-qwen35-mtp-linears-v1'
    report['tensor_manifest_model']=tensors['model']
    report['boundary']='Original production MTP projection calls from eager prefill/tail and replayed draft graphs, joined to post-load weight VAs and ELF ABI. Native factory parameter qualification only; attention, MTP state, accepted tokens and end-to-end native inference remain to integrate.'
    return raw,report



def decode_rotary(inventory):
    import struct
    from models.qwen3_5.capture import packed
    from kernels.capture.recording.inventory import elf_sections,parameter_layout
    data,tensors,events=fp8_context(inventory)
    owned={t['address']:t for t in tensors['tensors']}
    replayed={(r['pid'],r['executable'])for r in events if r['event']=='graph_replay'and r['phase'].startswith('production-')}
    for graph in events:
        if graph['event']!='graph_nodes'or(graph['pid'],graph['executable'])not in replayed:continue
        for node in graph['nodes']:
            if node.get('name')!='_fused_qk_rmsnorm_rope_gate_kernel':continue
            args=packed(node['parameters'])
            if len(args)!=120:continue
            addresses=struct.unpack_from('<9Q',args)
            if not all(a in owned for a in addresses[5:8]):continue
            if owned[addresses[5]]['name']!='layers.0.self_attn.q_norm.weight':continue
            source=next(r for r in data['triton']if r.get('function')==node['function']and r['pid']==graph['pid'])['arguments']
            if source['HAS_MROPE']or not source['HAS_PASS']or source['norm_beta']!=1.0 or source['eps']!=1e-6 or source['INPUT_DTYPE']!='triton.language.bfloat16' or source['positions_stride_t']!=1:
                raise ValueError('Original MTP rotary specialization needs another adapter')
            qh,kh,dim,rotary=[source[k]for k in ['num_q_heads','num_kv_heads','head_dim','rotary_dim']]
            rows=node['grid'][0];q=qh*dim;k=kh*dim;packed_width=2*q+2*k
            strides=struct.unpack_from('<7I',args,72)
            if strides!=(packed_width,packed_width,q,k,q,rotary,0):raise ValueError('Original MTP rotary layout differs')
            cache=owned[addresses[7]]
            if cache['dtype']!='torch.bfloat16'or cache['shape'][1]!=rotary:raise ValueError('MTP rotary cache is not original BF16')
            cache_rows=cache['shape'][0]
            sizes=[((rows-1)*s+w)*2 for s,w in zip(strides[:5],[2*q,k,q,k,q])]+[dim*2,dim*2,cache_rows*rotary*2,rows*8]
            for index in range(5,8):
                if owned[addresses[index]]['bytes']<sizes[index]:raise ValueError('Short original MTP model operand')
            module=Path(next(r for r in data['launches']if r.get('function')==node['function']and r['pid']==graph['pid']and r['name']==node['name'])['module_paths'][0])
            if parameter_layout(elf_sections(module)[0],node['name'])!=[(p['index'],p['offset'],p['size'])for p in node['parameters']]:raise ValueError('Original MTP rotary ELF ABI differs')
            words=[3,rows,qh,kh,dim,rotary,node['block'][0],node['dynamic_shared'],cache_rows]
            raw=bytearray(struct.pack('<8sII',b'MOSQKG01',1,len(words)))+struct.pack('<9I',*words)+struct.pack('<I',9)
            for a,n in zip(addresses,sizes):raw+=struct.pack('<2Q',a,n)
            raw+=struct.pack('<8I',*node['grid'],*node['block'],node['dynamic_shared'],len(args))+args
            return bytes(raw),dict(format='modelos-qwen35-mtp-rotary-v1',inventory=str(inventory),entry=node['name'],module=str(module),rows=rows,words=words,model_operands=[owned[a]['name']for a in addresses[5:8]],boundary='Original MTP BF16 single-position QK/Gemma/partial-RoPE/gate ABI; no native GPU arithmetic qualification')
    raise ValueError('No original replayed MTP rotary call with matching tensor owners')


def decode_gdn(inventory):
    """Read the original eager target-verification GDN CUDA call."""
    import struct
    from models.qwen3_5.capture import packed
    from kernels.capture.recording.inventory import elf_sections,parameter_layout
    data=json.loads(Path(inventory).read_text())
    node=next(r for r in data['launches'] if r['phase'].startswith('production-')
              and 'gdn_decode_post_conv_mtp_kernelIfLi3ELb0EE' in r['name'])
    args=packed(node['parameters'])
    if len(args)!=168 or node['block']!=[256,1,1] or node['dynamic_shared']!=0:
        raise ValueError('Original fused GDN MTP entry needs another adapter')
    module=Path(node['module_paths'][0])
    if parameter_layout(elf_sections(module)[0],node['name'])!=[(p['index'],p['offset'],p['size'])for p in node['parameters']]:
        raise ValueError('Original fused GDN ELF ABI differs')
    kh,vh,columns,bias=struct.unpack_from('<4I',args,96)
    norm_bf16=args[112];scale,eps=struct.unpack_from('<2I',args,116)
    strides=struct.unpack_from('<5Q',args,128);requests=node['grid'][0]
    if vh!=3*kh or not 1<=columns<=8 or bias not in(0,1,2) or norm_bf16 not in(0,1):
        raise ValueError('Original GDN scalar/type specialization differs')
    # Capacity for the staged query counts, not a claim about every runtime
    # replay length or the original whole-cache allocation size.
    tokens=requests*columns;slots=1+tokens;value=vh*128;channels=2*kh*128+value
    span=lambda stride,width:(tokens-1)*stride+width
    sizes=[span(strides[0],channels)*2,span(strides[1],vh)*2,span(strides[2],vh)*2,
           vh*4,vh*(4 if bias==0 else 2),requests*columns*4,(requests+1)*4,requests*4,
           ((slots-1)*strides[4]+value*128)*4,span(strides[3],value)*2,128*(2 if norm_bf16 else 4),tokens*value*2]
    addresses=struct.unpack_from('<12Q',args)
    words=[requests,tokens,kh,vh,columns,slots,bias,norm_bf16,scale,eps]
    raw=bytearray(struct.pack('<8s10I5Q',b'MOSMGS01',*words,*strides))
    for a,n in zip(addresses,sizes):raw+=struct.pack('<2Q',a,n)
    raw+=struct.pack('<8I',*node['grid'],*node['block'],node['dynamic_shared'],len(args))+args
    return bytes(raw),dict(format='modelos-qwen35-mtp-gdn-v1',inventory=str(inventory),entry=node['name'],module=str(module),words=words,strides=strides,
        source_api='https://github.com/vllm-project/vllm/blob/main/csrc/gdn/fused_gdn_decode_kernel.cu',
        boundary='Actual original production CUDA MTP verification program/ELF ABI, unchanged devicecode. Fixture extents admit one reservedzero plus distinct temporal slots; original full-pool capacity is not inferred. Caller still owns staged positive indices, accepted-prefix selection, Image binding, lifetimes and publication. No native MTP inference proof.')


def decode_input(inventory,checkpoint):
    import struct
    from models.qwen3_5.capture import packed
    from kernels.capture.recording.inventory import elf_sections,parameter_layout
    data,tensors,events=fp8_context(inventory)
    owners={t['address']:t['name']for t in tensors['tensors']}
    config=json.loads((Path(checkpoint)/'config.json').read_text())['text_config']
    hidden,vocab=config['hidden_size'],config['vocab_size']
    replayed={(r['pid'],r['executable'])for r in events if r['event']=='graph_replay'and r['phase'].startswith('production-')}
    embedding_pointers=set()
    for graph in events:
        if graph['event']!='graph_nodes'or(graph['pid'],graph['executable'])not in replayed:continue
        for node in graph['nodes']:
            if 'embedding'not in node.get('name',''):continue
            for arg in node.get('parameters',[]):
                if arg['size']==8:embedding_pointers.add(int.from_bytes(bytes.fromhex(arg['hex']),'little'))
    raw=bytearray(struct.pack('<8sI',b'MOSMTI01',0));cases=[];seen=set()
    for node in data['launches']:
        if not node['phase'].startswith('production-')or node['name']!='triton_red_fused_0':continue
        args=packed(node['parameters'])
        if len(args)!=80:continue
        addresses=list(struct.unpack_from('<7Q',args))
        if owners.get(addresses[2])!='pre_fc_norm_embedding.weight'or owners.get(addresses[4])!='pre_fc_norm_hidden.weight':continue
        rows,hidden_rows=struct.unpack_from('<2I',args,56)
        if rows!=hidden_rows or addresses[6]!=addresses[5]+hidden*2:raise ValueError('Original MTP concatenation view differs')
        key=(rows,node['function'])
        if key in seen:continue
        seen.add(key)
        module=Path(node['module_paths'][0])
        if parameter_layout(elf_sections(module)[0],node['name'])!=[(a['index'],a['offset'],a['size'])for a in node['parameters']]:raise ValueError('Original MTP input ELF ABI differs')
        sizes=[rows*4,vocab*hidden*2,hidden*2,rows*hidden*2,hidden*2,rows*hidden*4]
        words=[rows,hidden,vocab,node['block'][0],node['dynamic_shared']]
        raw+=struct.pack('<5I',*words)
        for a,n in zip(addresses[:6],sizes):raw+=struct.pack('<2Q',a,n)
        raw+=struct.pack('<8I',*node['grid'],*node['block'],node['dynamic_shared'],len(args))+args
        cases.append(dict(rows=rows,entry=node['name'],module=str(module),function=node['function'],shared_target_embedding=addresses[1]in embedding_pointers))
    if not cases:raise ValueError('No original MTP input calls with owned norm tensors')
    struct.pack_into('<I',raw,8,len(cases))
    return bytes(raw),dict(format='modelos-qwen35-mtp-input-v1',inventory=str(inventory),cases=cases,
        boundary='Actual production MTP int32 embedding/two-norm/concat calls; shared target embedding VA and norm owners reported, exact ELF ABI. No extra embedding payload or native inference proof.')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('inventory',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    raw,report=decode(a.inventory)
    with a.output.open('xb')as f:f.write(raw)
    with a.output.with_suffix('.json').open('x')as f:json.dump(report,f,indent=2)
    print(json.dumps(dict(cases=len(report['cases']),bytes=len(raw),boundary=report['boundary'])))

if __name__=='__main__':main()
