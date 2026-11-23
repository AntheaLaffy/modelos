# SPDX-License-Identifier: MIT
"""Prepare or publish original MTP inputs in the sole hybrid Image.

Receipts contain only metadata and original module paths. The actual Image is
updated only together with its consuming native head/state/runtime path.
"""
import argparse,copy,json,os,struct
from pathlib import Path
from tools.paths import paths,build_locks
from models.qwen3_5 import image,upgrade,specializations
from kernels.capture.image import native_image,native_descriptor
from kernels.capture.recording.inventory import elf_sections,parameter_layout

HEADER=struct.Struct('<8sIIQ16I')
PROJECTION=struct.Struct('<11I')
WEIGHTS=('fc.weight','layers.0.self_attn.qkv_proj.weight','layers.0.self_attn.o_proj.weight',
         'layers.0.mlp.gate_up_proj.weight','layers.0.mlp.down_proj.weight')
NONE=0xffffffff
FAMILIES=('MtpInput','MtpRope','MtpVector','MtpMatrix','MtpTensor','MtpReduction','MtpGdn')
COMPATIBLE={'MtpVector':('GateVector',),'MtpMatrix':('GateMatrix',),'MtpTensor':('GateTensor',),'MtpReduction':('GateReduction',)}


def retained_modules(old,stream):
    candidates={}
    def candidate(name,path):
        if path not in candidates.setdefault(name,[]):candidates[name].append(path)
    for p in old['inputs'].get('program_sources',[]):candidate(p['entry'],p['module'])
    for p in json.loads(Path(old['inputs']['modules']).read_text())['entries']:candidate(p['entry'],p['module'])
    for p in json.loads(Path(old['inputs']['inventory']).read_text())['launches']:
        for module in p.get('module_paths',[]):candidate(p['name'],module)
    functions=Path(old['inputs']['functions']).parent
    for name,file in [('__assertfail','fault.cubin'),('__cuda_syscall_asmFuncs','fault-asm.cubin')]:candidate(name,str(functions/file))
    modules=[]
    for p in old['layout']['programs']:
        if any((m['offset'],m['bytes'])==(p['offset'],p['bytes'])for m in modules):continue
        stream.seek(p['offset']);blob=stream.read(p['bytes'])
        if len(blob)!=p['bytes']:raise ValueError('Truncated current original module')
        names=[r['entry']for r in old['layout']['programs']if(r['offset'],r['bytes'])==(p['offset'],p['bytes'])]
        source=next((str(Path(path).resolve())for name in names for path in candidates.get(name,[])if Path(path).read_bytes()==blob),None)
        if source is None:raise ValueError('Retained original module source missing: '+p['entry'])
        modules.append(dict(offset=p['offset'],bytes=p['bytes'],blob=blob,index=p.get('module_index',len(modules)),source=source))
    return modules


def prepare(directory,source):
    directory,source=Path(directory),Path(source)
    old=json.loads((directory/'image.json').read_text());layout=old['layout'];meta=old['hybrid_metadata']
    with(directory/'image.bin').open('rb')as stream:
        native_descriptor.read_published(old,stream);stream.seek(meta['offset']);schema=stream.read(meta['bytes'])
        fields,templates,records=upgrade.metadata_parts(schema);modules=retained_modules(old,stream)
    if any(t['name'].startswith('mtp.')for t in layout['tensors']):raise ValueError('MTP inputs already present')
    inventory=json.loads((source/'kernel-inventory.json').read_text())
    tensors_path=source/'kernel-capture/tensors/tensors-329.json';tensors=json.loads(tensors_path.read_text())
    if not tensors.get('complete')or not tensors.get('model','').endswith('.Qwen3_5MultiTokenPredictor'):raise ValueError('Original complete MTP post-load tensors required')
    payload=tensors_path.parent/tensors['payload']['file']
    if payload.stat().st_size!=tensors['payload']['bytes']:raise ValueError('Truncated original MTP tensor payload')
    new=copy.deepcopy(old);programs=new['layout']['programs'];cursor=layout['programs_bytes']
    record_by_id={specializations.RECORD.unpack(row)[1]:row for row in records}
    program_sources=[]
    def ensure(row,family,extra=()):
        nonlocal cursor
        path=Path(row['module']).resolve(strict=True);name=row['entry'];blob=path.read_bytes()
        node=next(n for n in inventory['launches']if n['phase'].startswith('production-')and n['name']==name and str(path)in n.get('module_paths',[]))
        if parameter_layout(elf_sections(path)[0],name)!=[(a['index'],a['offset'],a['size'])for a in node['parameters']]:raise ValueError('Original MTP ELF ABI differs: '+name)
        m=next((m for m in modules if m['blob']==blob),None)
        if m is None:
            at=native_image.align(cursor);cursor=at+len(blob)
            m=dict(offset=layout['programs_offset']+at,bytes=len(blob),blob=blob,index=max((m['index']for m in modules),default=-1)+1,source=str(path));modules.append(m)
        found=next((i for i,p in enumerate(programs)if(p['offset'],p['bytes'],p['entry'])==(m['offset'],m['bytes'],name)),None)
        if found is not None:
            op=specializations.OPS[specializations.RECORD.unpack(record_by_id[found])[0]]
            if op not in(family,*COMPATIBLE.get(family,())):raise ValueError('Original entry bound to incompatible operation')
            return found,node
        ordinal=len(programs);programs.append(dict(role='kernel/'+str(ordinal),entry=name,offset=m['offset'],bytes=m['bytes'],module_index=m['index'],origin=path.parent.parent.name+'/'+path.name,function_only=False))
        raw=specializations.pack_record(ordinal,family,[*node['grid'],*node['block'],node['dynamic_shared']],list(extra));records.append(raw);record_by_id[ordinal]=raw
        program_sources.append(dict(entry=name,module=str(path)))
        return ordinal,node
    inp=json.loads((source/'mtp-input.json').read_text());rot=json.loads((source/'mtp-rotary.json').read_text());gdn=json.loads((source/'mtp-gdn.json').read_text())
    _,hidden,vocab,_,_=struct.unpack_from('<5I',(source/'mtp-input.bin').read_bytes(),12)
    rw=rot['words']
    input_id,input_node=ensure(inp['cases'][0],'MtpInput',[hidden,vocab])
    rope_id,rope_node=ensure(rot,'MtpRope',[*rw[2:6],rw[8],0,specializations.bits(1e-6),specializations.bits(1.0),0])
    gdn_id,gdn_node=ensure(gdn,'MtpGdn',[3,128,128,0,0])
    rows=[];linears=json.loads((source/'mtp-linears-prefill-r4.json').read_text())
    for case in linears['cases']:
        first=case['entries'][0];name=first['entry'];phase=0 if case['rows']==1 else(1 if case['rows']<=16 else 2)
        if phase==0:mode,variant,family=0,0,'MtpVector'
        elif 'wmma_tensorop' in name:mode,variant,family=(1 if len(case['entries'])==1 else 2),int('32x32' in name),'MtpMatrix'
        else:mode,variant,family=(4 if len(case['entries'])==1 else 3),int('256x64' in name),'MtpTensor'
        program,_=ensure(first,family,[variant])
        reduction=NONE;reduction_rows=0
        if len(case['entries'])>1:
            reduction,_=ensure(case['entries'][1],'MtpReduction');reduction_rows=32 if phase==2 else 16
        for name in case['weight_names']:
            rows.append((WEIGHTS.index(name),phase,case['rows'],case['columns'],case['inner'],mode,variant,case['splits'],program,reduction,reduction_rows))
    projection_bank=b''.join(PROJECTION.pack(*r)for r in rows)
    words=gdn['words'];rope_words=rot['words']
    mtp_fields=[len(rows),HEADER.size,input_id,input_node['block'][0],input_node['dynamic_shared'],rope_id,rope_node['block'][0],rope_node['dynamic_shared'],rope_words[8],gdn_id,words[6],words[7],words[8],words[9],words[4],0]
    mtp=HEADER.pack(b'MOSMTP01',1,HEADER.size,HEADER.size+len(projection_bank),*mtp_fields)+projection_bank
    # Append original physical extents at the former metadata position. Each
    # keeps its within-page alignment and every alias; raw source is untouched.
    extents=[];at=meta['offset']
    for e in tensors['extents']:
        offset=native_image.align(at)+(e['address']&4095);at=offset+e['bytes']
        extents.append(dict(offset=offset,bytes=e['bytes'],source=e['offset'],file=str(payload)))
    meta_at=native_image.align(at);old_views=fields[0];old_extents=fields[12];vrows=[];new_tensors=[]
    for i,t in enumerate(tensors['tensors']):
        shape,stride=t['shape'],t['stride'];dtype,width=image.DTYPES[t['dtype']]
        if len(shape)>4 or len(shape)!=len(stride)or t['bytes']!=width*(1+sum((n-1)*s for n,s in zip(shape,stride))):raise ValueError('Original MTP tensor geometry differs')
        physical=next(j for j,e in enumerate(tensors['extents'])if e['offset']<=t['offset']and t['offset']+t['bytes']<=e['offset']+e['bytes'])
        offset=extents[physical]['offset']+t['offset']-tensors['extents'][physical]['offset']
        vrows.append(image.VIEW.pack(old_views+i,dtype,len(shape),old_extents+physical,offset,t['bytes'],*(shape+[0]*(4-len(shape))),*(stride+[0]*(4-len(stride)))))
        new_tensors.append(dict(name='mtp.'+t['name'],offset=offset,bytes=t['bytes'],dtype='RAW'))
    old_view_bytes=schema[fields[1]:fields[1]+old_views*image.VIEW.size]
    layer_bytes=schema[fields[3]:fields[3]+fields[2]*4]
    extent_bytes=schema[fields[13]:fields[13]+old_extents*image.EXTENT.size]
    fields[0]+=len(vrows);fields[3]=fields[1]+fields[0]*image.VIEW.size;fields[12]+=len(extents)
    fields[13]=fields[3]+fields[2]*4;fields[15]=fields[13]+fields[12]*image.EXTENT.size
    frames_at=fields[15]+len(templates)*image.TEMPLATE.size;frames=bytearray();template_rows=[]
    for t in templates:
        template_rows.append(image.TEMPLATE.pack(t['kind'],t['program'],*t['shape'],frames_at+len(frames),len(t['frame'])));frames+=t['frame']
    body=old_view_bytes+b''.join(vrows)+layer_bytes+extent_bytes+b''.join(image.EXTENT.pack(e['offset'],e['bytes'])for e in extents)+b''.join(template_rows)+frames+specializations.HEADER.pack(b'MOSSPC01',1,len(records))+b''.join(records)+mtp
    updated=bytearray(image.HEADER.pack(b'MOSHYB01',3,image.HEADER.size,image.HEADER.size+len(body),*fields)+body)
    rope_at=native_image.align(meta_at+len(updated));delta=rope_at-layout['rope_offset']
    if delta<0:raise ValueError('MTP extension unexpectedly shrinks the tail')
    # New payload addresses are already in destination coordinates and may
    # overlap the OLD tail. Relocate only retained original views/extents.
    lo,hi=layout['rope_offset'],layout['rope_offset']+layout['rope_bytes']
    def relocate(at):
        offset,size=struct.unpack_from('<2Q',updated,at)
        if lo<=offset and offset+size<=hi:struct.pack_into('<Q',updated,at,offset+delta)
        elif offset<hi and lo<offset+size:raise ValueError('Retained tensor straddles the original rotary bank')
    for i in range(old_views):relocate(fields[1]+i*image.VIEW.size+16)
    for i in range(old_extents):relocate(fields[13]+i*image.EXTENT.size)
    for t in new['layout']['tensors']:
        if t['name']==image.META_NAME:continue
        if layout['rope_offset']<=t['offset']and t['offset']+t['bytes']<=layout['rope_offset']+layout['rope_bytes']:t['offset']+=delta
        elif t['offset']+t['bytes']>meta['offset']:raise ValueError('New MTP payload would replace a retained primary tensor')
    for p in programs:p['offset']+=delta
    new['layout']['tensors']=[t for t in new['layout']['tensors']if t['name']!=image.META_NAME]+new_tensors+[dict(name=image.META_NAME,offset=meta_at,bytes=len(updated),dtype='RAW',inline_bytes=updated.hex())]
    code_at=layout['programs_offset']+delta;code_bytes=native_image.align(cursor)
    new['layout'].update(weights_bytes=rope_at-layout['weights_offset'],rope_offset=rope_at,programs_offset=code_at,programs_bytes=code_bytes,bytes=native_image.align(code_at+code_bytes))
    new['hybrid_metadata'].update(offset=meta_at,bytes=len(updated),inline_bytes=len(updated),views=fields[0],physical_extents=fields[12],compiled_records=len(records),mtp_projections=len(rows))
    new['inputs'].setdefault('program_sources',[]).extend(program_sources)
    new['inputs']['mtp']=dict(source=str(source.resolve()),tensors=str(tensors_path),linears=str(source/'mtp-linears-prefill-r4.json'),input=str(source/'mtp-input.json'),rope=str(source/'mtp-rotary.json'),gdn=str(source/'mtp-gdn.json'))
    page,directory_bytes,info=native_descriptor.publication(new,native_image.transport_header(new))
    new['runtime_descriptor'].update(offset=info['offset'],bytes=info['bytes']);new['layout']['bytes']=info['image_bytes'];new['payload']['bytes']=info['image_bytes']
    report=dict(format='modelos-qwen35-mtp-image-preview-v1',source=str(source),original_image=str(directory/'image.bin'),image_bytes=info['image_bytes'],new_tensor_views=len(vrows),new_physical_extents=len(extents),new_programs=len(programs)-len(layout['programs']),projection_recipes=len(rows),metadata_bytes=len(updated),tail_delta=delta,
        payload_extents=extents,modules=[dict(offset=m['offset']+delta-code_at,bytes=m['bytes'],file=m['source'])for m in modules],
        shared_embedding=[c['shared_target_embedding']for c in inp['cases']],boundary='Small metadata/ABI/linkage preview only; original sole Image unchanged; no GPU activation, native MTP execution or performance proof')
    return new,page,directory_bytes,bytes(updated),report


def publish(directory, prepared):
    """Replace the sole Image in place, retaining its inode and primary bank.

    Raw tensor/module inputs stay in their recorded jobs. The rotary/code tail
    moves before any new MTP payload replaces its old location. The common
    header becomes valid only after all body writes and their fsync complete.
    The caller holds the canonical build's existing exclusive leases.
    """
    directory=Path(directory)
    manifest,page,descriptor,schema,report=prepared
    old=json.loads((directory/'image.json').read_text())
    before=old['layout'];after=manifest['layout']
    with (directory/'image.bin').open('r+b') as stream:
        native_descriptor.read_published(old,stream)
        stream.seek(0);stream.write(bytes(8));stream.flush();os.fsync(stream.fileno())
        report['tail_copy']=upgrade.move_forward(stream,before['rope_offset'],after['rope_offset'],
            before['programs_offset']+before['programs_bytes']-before['rope_offset'])
        for extent in report['payload_extents']:
            stream.seek(extent['offset'])
            native_image.copy_input(Path(extent['file']),stream,offset=extent['source'],count=extent['bytes'])
        stream.seek(manifest['hybrid_metadata']['offset']);stream.write(schema)
        for module in report['modules']:
            stream.seek(after['programs_offset']+module['offset'])
            native_image.copy_input(Path(module['file']),stream,count=module['bytes'])
        stream.seek(manifest['runtime_descriptor']['offset']);stream.write(descriptor)
        stream.truncate(report['image_bytes'])
        native_image.verify_program_payload(stream,after['programs'],report['image_bytes'])
        stream.flush();os.fsync(stream.fileno())
        stream.seek(0);stream.write(page);stream.flush();os.fsync(stream.fileno())
        native_descriptor.read_published(manifest,stream)
    (directory/'image.json').write_text(json.dumps(manifest,indent=2)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path);p.add_argument('--source',type=Path,required=True)
    p.add_argument('--receipt',type=Path,required=True)
    p.add_argument('--publish',action='store_true',help='Replace the sole canonical Image in place after preparing its receipt')
    a=p.parse_args()
    with build_locks(paths['build'],exclusive=a.publish):
        prepared=prepare(a.directory,a.source)
        manifest,page,directory,schema,report=prepared
        a.receipt.mkdir(exist_ok=False)
        for name,raw in [('header.bin',page),('directory.bin',directory),('schema.bin',schema)]:(a.receipt/name).write_bytes(raw)
        (a.receipt/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        (a.receipt/'plan.json').write_text(json.dumps(report,indent=2)+'\n')
        (a.receipt/'programs.tsv').write_text(''.join(f"{m['offset']}\t{m['bytes']}\t{m['file']}\n"for m in report['modules']))
        if a.publish:
            inode=(a.directory/'image.bin').stat().st_ino
            publish(a.directory,prepared)
            report.update(published=True,source_inode=inode,published_inode=(a.directory/'image.bin').stat().st_ino,
                boundary='Sole canonical Image updated in place from retained original tensors/modules; no GPU or performance qualification')
            (a.receipt/'publication.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps({k:v for k,v in report.items()if k not in('modules','payload_extents')}))

if __name__=='__main__':main()
