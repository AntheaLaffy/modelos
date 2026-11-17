# SPDX-License-Identifier: MIT
"""Read original generated FlashInfer fields and paired attention/merge calls."""
import argparse
import functools
import json
from pathlib import Path
import struct
import subprocess
from models.qwen3_5.capture import fp8_context,packed
from models.qwen3_5.blockscaled import arguments
from kernels.capture.recording.inventory import elf_sections,parameter_layout

# DefaultAttention's witnessed type disables these three pointer operands.
# The ALiBi field is non-null in the original run but never read by that type.
DISABLED=('maybe_custom_mask','maybe_mask_indptr','maybe_alibi_slopes')
POINTERS=('q','paged_kv.k_data','paged_kv.v_data','paged_kv.indices','paged_kv.indptr',
          'paged_kv.last_page_len','paged_kv.rope_pos_offset','q_indptr','o','lse',
          'request_indices','qo_tile_indices','kv_tile_indices','merge_indptr','o_indptr',
          'block_valid_mask','kv_chunk_size_ptr','total_num_rows')


@functools.cache
def signature(name):return subprocess.check_output(['c++filt','--no-recurse-limit',name],text=True).strip()


def decode(inventory,layouts):
    data,_,events=fp8_context(inventory);root=Path(data['run']).parent
    schema=json.loads(Path(layouts).read_text())['paged_attention']
    boot=(root/'guest/eval-boot.log').read_text()
    capacity=int(next(line for line in boot.splitlines() if 'KV Cache is allocated.' in line).split('#tokens: ',1)[1].split(',',1)[0])
    context=int(next(line for line in boot.splitlines() if 'max_total_num_tokens=' in line).split('context_len=',1)[1].split(',',1)[0])
    replayed={(r['pid'],r['executable']) for r in events if r['event']=='graph_replay' and r['phase'].startswith('production-')}
    graph=next(r for r in events if r['event']=='graph_nodes' and (r['pid'],r['executable']) in replayed)
    raw=bytearray(struct.pack('<8sI',b'MOSATTN1',0));reports=[]
    for index,node in enumerate(graph['nodes']):
        if 'BatchPrefillWithPagedKVCacheKernel' not in node.get('name',''):continue
        text=signature(node['name'])
        if not ('Kernel<true,' in text and 'DefaultAttention<false, false, false, false>' in text and ', PagedParams>' in text):
            raise ValueError('Original attention entry uses another declared specialization')
        merge=graph['nodes'][index+1]
        if 'PersistentVariableLengthMergeStatesKernel' not in merge.get('name',''):raise ValueError('Original split attention lacks adjacent merge')
        original=packed(node['parameters']);mp=packed(merge['parameters'])
        if len(original)!=schema['parameter_bytes']:raise ValueError('Original attention extent differs from generated SDK type')
        fields={name:original[f['offset']:f['offset']+f['bytes']] for name,f in schema.items() if isinstance(f,dict)}
        integer=lambda n:int.from_bytes(fields[n],'little')
        dim=schema['head_dim_qk'];outdim=schema['head_dim_vo']
        traits=arguments(text,'flashinfer::KernelTraits')
        number=lambda v:int(v.removesuffix('u'))
        merge_traits=arguments(signature(merge['name']),'flashinfer::PersistentVariableLengthMergeStatesKernel')
        if [number(traits[4])*16,number(traits[5])*16]!=[dim,outdim] or number(merge_traits[0])*number(merge_traits[1])!=outdim:
            raise ValueError('Original attention/merge compiled dimensions differ from generated config')
        rows=integer('max_total_num_rows');requests=integer('paged_kv.batch_size');heads=integer('num_qo_heads')
        page_size=struct.unpack('<5I',fields['paged_kv.page_size'])[0]
        pages=(capacity+page_size)//page_size;kh=integer('paged_kv.num_heads');indices=requests*((context+page_size-1)//page_size)
        blocks=integer('padded_batch_size');partials=rows*blocks
        qstr=[integer('q_stride_n'),integer('q_stride_h')]
        ks=[integer('paged_kv.'+n) for n in ('stride_page','stride_n','stride_h')]
        vs=[integer('paged_kv.v_'+n) for n in ('stride_page','stride_n','stride_h')]
        words=[rows,requests,heads,dim,outdim,pages,page_size,kh,indices,*qstr,*ks,*vs,blocks,partials,
               integer('partition_kv'),1,integer('window_left')]
        if len(words)!=22:raise ValueError('Attention fixture geometry is incomplete')
        span=lambda axes,width:width*(1+sum((n-1)*s for n,s in axes))
        sizes=[span([(rows,qstr[0]),(heads,qstr[1]),(dim,1)],2),
               span([(pages,ks[0]),(page_size,ks[1]),(kh,ks[2]),(dim,1)],1),
               span([(pages,vs[0]),(page_size,vs[1]),(kh,vs[2]),(outdim,1)],1),
               indices*4,(requests+1)*4,requests*4,requests*4,(requests+1)*4,
               partials*heads*outdim*2,partials*heads*4,blocks*4,blocks*4,blocks*4,
               (rows+1)*4,(requests+1)*4,blocks,4,4]
        views=[(integer(name),size if integer(name) else 0) for name,size in zip(POINTERS,sizes)]
        merged=struct.unpack_from('<Q',mp,24)[0];merged_lse=struct.unpack_from('<Q',mp,32)[0]
        views += [(merged,rows*heads*outdim*2),(merged_lse,rows*heads*4 if merged_lse else 0)]
        if tuple(struct.unpack_from('<Q',mp,at)[0] for at in (0,8,16,48))!=tuple(integer(n) for n in ('o','lse','merge_indptr','total_num_rows')):
            raise ValueError('Original attention/merge plan or output operands differ')
        if struct.unpack_from('<I',mp,40)[0]!=rows or struct.unpack_from('<I',mp,56)[0]!=heads:raise ValueError('Original merge shape differs')
        reference=bytearray(len(original));selected=0
        for name,field in schema.items():
            if not isinstance(field,dict) or name in DISABLED:continue
            at,n=field['offset'],field['bytes'];reference[at:at+n]=original[at:at+n];selected+=n
        # These optional semantic inputs are absent in the captured Qwen path.
        # Do not silently reinterpret an entry requiring them as this adapter.
        for name in ('maybe_prefix_len_ptr','maybe_token_pos_in_items_ptr','maybe_max_item_len_ptr','maybe_k_cache_sf','maybe_v_cache_sf','token_pos_in_items_len'):
            if integer(name):raise ValueError('Original attention has another semantic input: '+name)
        floats=[struct.unpack('<d',fields[n])[0] for n in ('sm_scale','rope_rcp_scale','rope_rcp_theta')]
        frame=struct.pack('<22I3d',*words,*floats)
        entries=[]
        for n in [node,merge]:
            frame+=struct.pack('<7I',*n['grid'],*n['block'],n['dynamic_shared'])
            source=next(r for r in data['launches'] if r.get('function')==n['function'] and r['pid']==graph['pid'] and r['name']==n['name'] and r['parameters'])
            module=Path(source['module_paths'][0]);actual=parameter_layout(elf_sections(module)[0],n['name'])
            if actual!=[(p['index'],p['offset'],p['size']) for p in n['parameters']]:raise ValueError('Original attention ELF ABI differs')
            entries.append(dict(name=n['name'],module=str(module),grid=n['grid'],block=n['block'],shared=n['dynamic_shared']))
        for address,size in views:frame+=struct.pack('<QQ',address,size)
        frame+=reference+mp;raw+=struct.pack('<I',len(frame))+frame
        reports.append(dict(geometry=words,entries=entries,selected_bytes=selected,
            omitted_bytes=len(original)-selected,disabled_nonnull=[n for n in DISABLED if integer(n)],
            views=[dict(name=n,address=a,bytes=b) for n,(a,b) in zip([*POINTERS,'merged','merged_lse'],views)]))
    struct.pack_into('<I',raw,8,len(reports))
    return bytes(raw),dict(format='modelos-qwen35-attention-source-v1',inventory=str(Path(inventory).resolve()),
        layouts=str(Path(layouts).resolve()),cache_tokens=capacity,context=context,cases=reports,
        capacity_evidence=dict(log=str(root/'guest/eval-boot.log'),source='Original MHATokenToKVPool uses size+page_size physical slots; source FlashInfer graph indices reserve max_num_tokens*max_context_len',
            bound='Conservative source row/plan capacities; CPU reconstruction does not inspect GPU plan contents or qualify its execution'),
        boundary='Original generated ABI and ELF, owned-view parameter reconstruction with disabled mask/ALiBi and host padding omitted; no native inference')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('inventory',type=Path);p.add_argument('--layouts',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();raw,report=decode(a.inventory,a.layouts)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('xb') as f:f.write(raw)
    with a.output.with_suffix('.json').open('x') as f:f.write(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(cases=len(report['cases']),bytes=len(raw),boundary=report['boundary'])))


if __name__=='__main__':main()
