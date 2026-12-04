# SPDX-License-Identifier: MIT
"""Package original hybrid model inputs in the common native v3 Image.

Physical tensor extents retain their aliases and within-page alignment.
Only model-private metadata interprets dtype/shape/stride and layer kinds.
The producer uses existing common headers/directories and creates no runtime.
"""
import argparse
import json
from pathlib import Path
import struct
from kernels.capture.image import native_image,native_descriptor
from kernels.capture.image.metadata import producer_commit
from kernels.capture.recording.inventory import elf_sections
from models.qwen3_5.capture import fp8_context,source_graphs
from tools.paths import paths,build_locks

HEADER=struct.Struct('<8sIIQ16I')
VIEW=struct.Struct('<4I10Q')
EXTENT=struct.Struct('<2Q')
TEMPLATE=struct.Struct('<7I')
META_NAME='modelos.qwen3_5'
DTYPES={'torch.bfloat16':(0,2),'torch.float32':(1,4),'torch.float8_e4m3fn':(2,1),'torch.uint8':(3,1),'torch.int64':(4,8)}


def tensor_layout(source,start,rotary):
    """Map original file intervals, without retaining original GPU addresses."""
    cursor=start;extents=[None]*len(source['extents'])
    for i,e in enumerate(source['extents']):
        if i==rotary:continue
        at=native_image.align(cursor)+(e['address']&4095)
        extents[i]=dict(offset=at,bytes=e['bytes'],source=e['offset']);cursor=at+e['bytes']
    return native_image.align(cursor),extents


def template_inputs(path,kind):
    raw=Path(path).read_bytes();report=json.loads(Path(path).with_suffix('.json').read_text())
    magic={1:b'MOSFP4B1',2:b'MOSF8B01',3:b'MOSNVJB1',4:b'MOSTMQB1'}[kind]
    if raw[:8]!=magic:raise ValueError('Original template bank kind differs')
    count=struct.unpack_from('<I',raw,8)[0];at=12;result=[]
    if count!=len(report['cases']):raise ValueError('Original template report count differs')
    for case in report['cases']:
        n=struct.unpack_from('<I',raw,at)[0];at+=4;frame=raw[at:at+n];at+=n
        if kind==4:
            from models.qwen3_5.quantization import tma_template
            frame=tma_template(frame)
        elif len(frame)!=n or struct.unpack_from('<I',frame,12 if kind==3 else 28)[0]!=n:raise ValueError('Truncated original shape template')
        if kind==1:
            at+=6*16;size=struct.unpack_from('<I',raw,at)[0];at+=4+size
        elif kind==2:at+=28+8*16+28+56+736
        elif kind==3:at+=5*16+640
        result.append(dict(kind=kind,frame=frame,module=case['module'],entry=case['name'] if kind in (1,4) else case['entry']))
    if at!=len(raw):raise ValueError('Trailing/truncated source template bank')
    return result


def programs(plan,inventory,functions):
    """Keep complete original containers and explicit callable dependencies."""
    rows=json.loads(Path(plan).read_text())['entries'];data=json.loads(Path(inventory).read_text())
    # The original sampler runs outside the serving graph.
    for node in data['launches']:
        if 'ArgMaxOpsIf' in node.get('name','') and node['parameters'] and node['phase'].startswith('production-'):
            rows.append(dict(module=node['module_paths'][0],entry=node['name']));break
    else:raise ValueError('Original FP32 ArgMax entry is missing')
    helpers={}
    for filename in data['modules']:
        module=Path(data['run'])/filename
        sections=elf_sections(module)[0]
        for entry in ['__assertfail','__cuda_syscall_asmFuncs']:
            if '.text.'+entry in sections:helpers.setdefault(entry,str(module))
    for entry,module in helpers.items():rows.append(dict(module=module,entry=entry,function_only=True))
    # Driver callable modules are not kernel launches and may be absent from
    # CUPTI's model recordings. Reuse the existing original libcuda extraction
    # that supplies this same hardware ABI to the common native Image path.
    functions=Path(functions);receipt=json.loads((functions/'fault.json').read_text())
    for entry,file in [('__assertfail','fault.cubin'),('__cuda_syscall_asmFuncs','fault-asm.cubin')]:
        if entry not in helpers:
            field='symbol' if entry=='__assertfail' else 'asm_symbol'
            if receipt.get(field)!=entry:raise ValueError('Original driver callable input differs: '+entry)
            rows.append(dict(module=str(functions/file),entry=entry,function_only=True))
    modules=[];result=[];lookup={};identities={};cursor=0
    for row in rows:
        path=str(Path(row['module']).resolve(strict=True))
        if path not in identities:
            blob=Path(path).read_bytes()
            index=next((i for i,m in enumerate(modules) if m['blob']==blob),None)
            if index is None:
                index=len(modules);at=native_image.align(cursor)
                modules.append(dict(path=path,blob=blob,offset=at,bytes=len(blob)));cursor=at+len(blob)
            identities[path]=index
        index=identities[path];key=(index,row['entry'])
        existing=next((i for i,r in enumerate(result) if r['module_index']==index and r['entry']==row['entry']),None)
        if existing is None:
            existing=len(result);m=modules[index]
            role={'__assertfail':'assertfail','__cuda_syscall_asmFuncs':'assertfail_asm'}.get(row['entry'],'kernel/'+str(existing))
            result.append(dict(role=role,entry=row['entry'],offset=m['offset'],bytes=m['bytes'],module_index=index,
                origin=Path(path).parent.parent.name+'/'+Path(path).name,function_only=row.get('function_only',False)))
        lookup[path,row['entry']]=existing
    return modules,result,lookup,native_image.align(cursor)


def metadata(source,extents,views,config,slots,templates,program_lookup):
    count=len(views);layers=config['layer_types'];views_at=HEADER.size;layers_at=views_at+count*VIEW.size
    extents_at=layers_at+4*len(layers);templates_at=extents_at+len(extents)*EXTENT.size
    unique=[]
    for row in templates:
        program=program_lookup[str(Path(row['module']).resolve()),row['entry']]
        if not any(r['kind']==row['kind'] and r['program']==program and r['frame']==row['frame'] for r in unique):
            unique.append(dict(row,program=program))
    frames_at=templates_at+len(unique)*TEMPLATE.size;frames=bytearray();tpl=[]
    for row in unique:
        frame=row['frame'];shape=struct.unpack_from('<3I',frame,16 if row['kind'] in (3,4) else 32)
        tpl.append(TEMPLATE.pack(row['kind'],row['program'],*shape,frames_at+len(frames),len(frame)));frames+=frame
    vrows=[]
    for ordinal,t in enumerate(views):
        shape,stride=t['shape'],t['stride']
        if len(shape)>4 or len(shape)!=len(stride) or t['dtype'] not in DTYPES:raise ValueError('Unsupported original tensor layout')
        dtype,width=DTYPES[t['dtype']]
        if any(n<=0 for n in shape) or any(n<0 for n in stride):raise ValueError('Invalid original tensor stride')
        size=width*(1+sum((n-1)*s for n,s in zip(shape,stride)))
        if size!=t['bytes']:raise ValueError('Original dtype/shape/stride span differs: '+t['name'])
        physical=next(i for i,e in enumerate(source['extents']) if e['offset']<=t['offset'] and t['offset']+size<=e['offset']+e['bytes'])
        offset=extents[physical]['offset']+t['offset']-source['extents'][physical]['offset']
        vrows.append(VIEW.pack(ordinal,dtype,len(shape),physical,offset,size,*(shape+[0]*(4-len(shape))),*(stride+[0]*(4-len(stride)))))
    layer_words=[]
    for kind in layers:
        if kind not in ('linear_attention','full_attention'):raise ValueError('Unknown original hybrid layer kind')
        layer_words.append(int(kind=='full_attention'))
    body=b''.join(vrows)+struct.pack('<%dI'%len(layer_words),*layer_words)+b''.join(EXTENT.pack(e['offset'],e['bytes']) for e in extents)+b''.join(tpl)+frames
    fields=[count,views_at,len(layers),layers_at,config['linear_num_key_heads'],config['linear_num_value_heads'],config['linear_key_head_dim'],config['linear_value_head_dim'],
        config['linear_conv_kernel_dim'],slots,int(config['head_dim']*config['partial_rotary_factor']),config['max_position_embeddings'],len(extents),extents_at,len(unique),templates_at]
    return HEADER.pack(b'MOSHYB01',1,HEADER.size,HEADER.size+len(body),*fields)+body,len(unique)


def plan(source_path,inventory,module_plan,checkpoint,catalog,template_banks,functions):
    import tomllib
    source_path=Path(source_path);source=json.loads(source_path.read_text())
    if source.get('format')!='modelos-original-tensors-v1' or not source.get('complete'):raise ValueError('Incomplete original loaded tensors')
    payload=source_path.parent/source['payload']['file']
    if payload.stat().st_size!=source['payload']['bytes']:raise ValueError('Changed original tensor payload')
    top=json.loads((Path(checkpoint)/'config.json').read_text());config=top['text_config']
    if top['model_type']!='qwen3_5':raise ValueError('Original checkpoint is another architecture')
    views=sorted(source['tensors'],key=lambda t:t['name'])
    caches=[t for t in views if t['name'].endswith('.rotary_emb.cos_sin_cache')]
    locations={(t['offset'],t['bytes']) for t in caches}
    if len(locations)!=1:raise ValueError('Original rotary aliases need another physical layout')
    cache_at,cache_bytes=next(iter(locations))
    rotary=next(i for i,e in enumerate(source['extents']) if e['offset']<=cache_at and cache_at+cache_bytes<=e['offset']+e['bytes'])
    # Export intervals may coalesce adjacent allocations. Move that ENTIRE
    # physical interval to the second constant bank, preserving every alias.
    rotary_source=source['extents'][rotary];rope_prefix=rotary_source['address']&4095
    meta_at,extents=tensor_layout(source,native_image.PAGE,rotary)
    modules,code,lookup,code_bytes=programs(module_plan,inventory,functions)
    d,_,_=fp8_context(inventory);conv=next(t for t in d['triton'] if t['name']=='_fused_qkvzba_causal_conv1d_update_contiguous_kernel')
    slots=conv['arguments']['NUM_STATE_SLOTS'];templates=[]
    for path,kind in template_banks:templates+=template_inputs(path,kind)
    # Metadata length is independent of the file offsets it carries.
    extents[rotary]=dict(offset=0,bytes=rotary_source['bytes'],source=rotary_source['offset'])
    model_data,_=metadata(source,extents,views,config,slots,templates,lookup)
    rope_at=native_image.align(meta_at+len(model_data));extents[rotary]['offset']=rope_at+rope_prefix
    model_data,template_count=metadata(source,extents,views,config,slots,templates,lookup)
    rope_bytes=rope_prefix+rotary_source['bytes'];code_at=native_image.align(rope_at+rope_bytes)
    tensors=[]
    for t in views:
        i=next(i for i,e in enumerate(source['extents']) if e['offset']<=t['offset'] and t['offset']+t['bytes']<=e['offset']+e['bytes'])
        tensors.append(dict(name=t['name'],offset=extents[i]['offset']+t['offset']-source['extents'][i]['offset'],bytes=t['bytes'],dtype='RAW'))
    tensors.append(dict(name=META_NAME,offset=meta_at,bytes=len(model_data),dtype='RAW',inline_bytes=model_data.hex()))
    code=[dict(r,offset=code_at+r['offset']) for r in code]
    layout=dict(weights_offset=native_image.PAGE,weights_bytes=rope_at-native_image.PAGE,rope_offset=rope_at,rope_bytes=rope_bytes,
        programs_offset=code_at,programs_bytes=code_bytes,bytes=native_image.align(code_at+code_bytes),tensors=tensors,programs=code)
    registration=tomllib.loads(Path(catalog).read_text())
    manifest=dict(format='modelos-native-image-v1',architecture='qwen3_5',producer_commit=producer_commit(),configuration=config,
        catalog=registration,serving=registration['serving'],numerical=dict(backend='original-sglang-flashinfer',max_kv_splits=registration['execution']['max_kv_splits']),
        execution=dict(backend='flashinfer',max_kv_splits=registration['execution']['max_kv_splits']),layout=layout,
        checkpoint=dict(path=str(Path(checkpoint).resolve()/'config.json')),payload=dict(file='image.bin',bytes=layout['bytes']),
        inputs=dict(tensors=str(source_path.resolve()),inventory=str(Path(inventory).resolve()),modules=str(Path(module_plan).resolve()),templates=[str(Path(p).resolve()) for p,_ in template_banks],functions=str(Path(functions).resolve()/'fault.json')),
        hybrid_metadata=dict(name=META_NAME,offset=meta_at,bytes=len(model_data),inline_bytes=len(model_data),views=len(views),physical_extents=len(extents),templates=template_count,state_slots=slots),
        boundary='Original static tensors/code and model-owned pointer-free layout/template metadata through the shared Image directory; activation, module linking and inference remain unqualified')
    # Exercise the existing serializer before any large output write.
    native_descriptor.encode(manifest)
    return manifest,payload,extents,modules,model_data


def publish(output,prepared):
    manifest,payload,extents,modules,model_data=prepared;output=Path(output)
    output.mkdir(parents=True,exist_ok=False);partial=output/'image.bin.next'
    with partial.open('x+b') as stream:
        stream.write(bytes(native_image.PAGE))
        for e in sorted(extents,key=lambda e:e['offset']):
            stream.write(bytes(e['offset']-stream.tell()));native_image.copy_input(payload,stream,offset=e['source'],count=e['bytes'])
        stream.seek(manifest['hybrid_metadata']['offset']);stream.write(model_data)
        for m in modules:
            stream.seek(manifest['layout']['programs_offset']+m['offset']);stream.write(m['blob'])
        stream.truncate(manifest['layout']['bytes']);stream.seek(0);stream.write(native_image.transport_header(manifest))
        native_image.verify_program_payload(stream,manifest['layout']['programs'],manifest['layout']['bytes'])
        manifest=native_descriptor.append_to_unpublished(stream,manifest)
        stream.flush()
    partial.replace(output/'image.bin');(output/'image.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest


def summary(manifest,path):
    return dict(image=str(path),image_bytes=manifest['payload']['bytes'],
        **manifest['hybrid_metadata'],boundary=manifest['boundary'])


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--tensors',type=Path,required=True);p.add_argument('--inventory',type=Path,required=True)
    p.add_argument('--modules',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--catalog',type=Path,required=True)
    p.add_argument('--functions',type=Path,required=True,help='Existing original libcuda callable modules and their receipt')
    p.add_argument('--fp4-bank',type=Path,action='append',default=[]);p.add_argument('--fp8-bank',type=Path,action='append',default=[]);p.add_argument('--nvjet-bank',type=Path,action='append',default=[])
    p.add_argument('--output',type=Path,required=True);p.add_argument('--plan',type=Path,help='Write a small plan without publishing the Image');a=p.parse_args()
    with build_locks(paths['build'],exclusive=a.plan is None):
        prepared=plan(a.tensors,a.inventory,a.modules,a.checkpoint,a.catalog,[(v,1) for v in a.fp4_bank]+[(v,2) for v in a.fp8_bank]+[(v,3) for v in a.nvjet_bank],a.functions)
        if a.plan:
            # A plan exports retained capture metadata, not an Image disk.
            directory=native_descriptor.encode(prepared[0]);values=list(native_image.HEADER.unpack(native_image.transport_header(prepared[0])))
            offset=native_image.align(prepared[0]['layout']['programs_offset']+prepared[0]['layout']['programs_bytes'])
            values[1]=3;values[3]=native_image.align(offset+len(directory))
            header=(native_image.HEADER.pack(*values)+struct.pack('<8sQQII',b'MOSDESC1',offset,len(directory),1,0)).ljust(native_image.PAGE,b'\0')
            publication=dict(offset=offset,bytes=len(directory),image_bytes=values[3])
            manifest=dict(prepared[0],publication=publication)
            with a.plan.open('x') as f:json.dump(manifest,f,indent=2)
            preview=a.plan.with_suffix('');preview.mkdir(exist_ok=False)
            (preview/'header.bin').write_bytes(header);(preview/'directory.bin').write_bytes(directory);(preview/'schema.bin').write_bytes(prepared[4])
            print(json.dumps(dict(image_bytes=publication['image_bytes'],preview=str(preview),**manifest['hybrid_metadata'],boundary=manifest['boundary'])))
        else:
            manifest=publish(a.output,prepared);print(json.dumps(summary(manifest,a.output/'image.bin')))


if __name__=='__main__':main()
