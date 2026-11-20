# SPDX-License-Identifier: MIT
"""Extend the sole hybrid Image with original prefill entries and shape banks.

Existing Program IDs and the primary weight bank stay fixed. The rotary/code
tail and all its coalesced tensor aliases move when metadata outgrows padding. One Image
is updated under both canonical writer leases, with its valid header last.
"""
import argparse,copy,json,os,struct
from pathlib import Path
from models.qwen3_5 import image,prefill,prefill_qkv,specializations
from models.qwen3_5.capture import fp8_context,source_graphs,packed
from kernels.capture.image import native_image,native_descriptor
from kernels.capture.image.metadata import producer_commit
from kernels.capture.recording.inventory import elf_sections,parameter_layout
from tools.paths import paths,build_locks

def metadata_parts(raw):
    h=image.HEADER.unpack_from(raw);fields=list(h[4:])
    if h[:3]!=(b'MOSHYB01',2,image.HEADER.size) or h[3]!=len(raw):raise ValueError('Expected current version-two hybrid metadata')
    rows=[];end=fields[15]+fields[14]*image.TEMPLATE.size
    for i in range(fields[14]):
        kind,program,m,n,k,at,size=image.TEMPLATE.unpack_from(raw,fields[15]+i*image.TEMPLATE.size)
        if at<fields[15]+fields[14]*image.TEMPLATE.size or at+size>len(raw):raise ValueError('Invalid current hybrid template extent')
        rows.append(dict(kind=kind,program=program,shape=[m,n,k],frame=raw[at:at+size]));end=max(end,at+size)
    bank=raw[end:];magic,version,count=specializations.HEADER.unpack_from(bank)
    if magic!=b'MOSSPC01' or version!=1 or len(bank)!=16+count*72:raise ValueError('Invalid current compiled-fact tail')
    return fields,rows,[bank[16+i*72:16+(i+1)*72] for i in range(count)]

def select_template(templates,selected):
    """An explicitly supplied source bank selects its exact operation shape.

    The runtime returns the first exact match. Appending a new source plan
    behind the old plan would leave that old arithmetic selected forever.
    FP8 XMMA and nvjet share that runtime query; quantizers are independent.
    """
    family=lambda kind:2 if kind in (2,3) else kind
    matches=[i for i,t in enumerate(templates)if family(t['kind'])==family(selected['kind'])and t['shape']==selected['shape']]
    if not matches:templates.append(selected);return
    templates[matches[0]]=selected
    for i in reversed(matches[1:]):del templates[i]

def assemble_metadata(old,templates,records):
    fields,_,_=metadata_parts(old);fields[14]=len(templates);at=fields[15]+len(templates)*image.TEMPLATE.size
    rows=[];frames=bytearray()
    for t in templates:
        rows.append(image.TEMPLATE.pack(t['kind'],t['program'],*t['shape'],at+len(frames),len(t['frame'])));frames+=t['frame']
    body=old[image.HEADER.size:fields[15]]+b''.join(rows)+frames+specializations.HEADER.pack(b'MOSSPC01',1,len(records))+b''.join(records)
    return bytearray(image.HEADER.pack(b'MOSHYB01',2,image.HEADER.size,image.HEADER.size+len(body),*fields)+body)

def relocate_metadata(schema,rope,delta):
    """Move every alias of an entire physical rotary-bank interval together."""
    fields=list(image.HEADER.unpack_from(schema)[4:]);lo,hi=rope
    def relocated(at,size):
        if lo<=at and at+size<=hi:return at+delta
        if at<hi and lo<at+size:raise ValueError('Hybrid view straddles the rotary bank')
        return at
    for i in range(fields[0]):
        at=fields[1]+i*image.VIEW.size+16;offset,size=struct.unpack_from('<2Q',schema,at)
        struct.pack_into('<Q',schema,at,relocated(offset,size))
    for i in range(fields[12]):
        at=fields[13]+i*image.EXTENT.size;offset,size=image.EXTENT.unpack_from(schema,at)
        struct.pack_into('<Q',schema,at,relocated(offset,size))

def move_forward(stream,source,destination,size,chunk=8<<20):
    """A bounded reverse memmove inside the same Image; no payload copy file."""
    if destination<source or chunk<=0 or size<0:raise ValueError('Invalid forward tail movement')
    if destination==source:return dict(bytes=0,read_after_write_mismatches=0)
    remaining=size;mismatches=0
    while remaining:
        n=min(chunk,remaining);at=remaining-n;stream.seek(source+at);raw=stream.read(n)
        if len(raw)!=n:raise ValueError('Truncated current Image tail')
        stream.seek(destination+at)
        if stream.write(raw)!=n:raise OSError('Short same-Image tail write')
        stream.seek(destination+at);observed=stream.read(n)
        if len(observed)!=n:raise OSError('Short same-Image tail readback')
        if observed!=raw:mismatches+=sum(a!=b for a,b in zip(raw,observed))
        remaining=at
    return dict(bytes=size,read_after_write_mismatches=mismatches)

def prepare(directory,gdn_inventory,prompt_inventory,banks):
    directory=Path(directory);old=json.loads((directory/'image.json').read_text());layout=old['layout'];meta=old['hybrid_metadata']
    with (directory/'image.bin').open('rb') as stream:
        native_descriptor.read_published(old,stream);stream.seek(meta['offset']);schema=stream.read(meta['bytes'])
        _,templates,records=metadata_parts(schema);modules=[]
        for p in layout['programs']:
            if any(m['offset']==p['offset'] and m['bytes']==p['bytes'] for m in modules):continue
            stream.seek(p['offset']);blob=stream.read(p['bytes'])
            if len(blob)!=p['bytes']:raise ValueError('Truncated current Program container')
            modules.append(dict(offset=p['offset'],bytes=p['bytes'],blob=blob,index=p.get('module_index',len(modules))))
    candidates={}
    def candidate(name,path):
        if path not in candidates.setdefault(name,[]):candidates[name].append(path)
    for p in old['inputs'].get('program_sources',[]):candidate(p['entry'],p['module'])
    for p in json.loads(Path(old['inputs']['modules']).read_text())['entries']:candidate(p['entry'],p['module'])
    initial=json.loads(Path(old['inputs']['inventory']).read_text())
    for p in initial['launches']:
        for module in p.get('module_paths',[]):candidate(p['name'],module)
    functions=Path(old['inputs']['functions']).parent
    candidate('__assertfail',str(functions/'fault.cubin'));candidate('__cuda_syscall_asmFuncs',str(functions/'fault-asm.cubin'))
    for m in modules:
        names=[p['entry'] for p in layout['programs'] if (p['offset'],p['bytes'])==(m['offset'],m['bytes'])]
        m['source']=next((str(Path(p).resolve()) for name in names for p in candidates.get(name,[]) if Path(p).read_bytes()==m['blob']),None)
        if m['source'] is None:raise ValueError('Retained original Program source missing: '+names[0])
    new=copy.deepcopy(old);new['producer_commit']=producer_commit();programs=new['layout']['programs'];old_records=len(records)
    record_by_program={specializations.RECORD.unpack(r)[1]:r for r in records};additions=[];cursor=layout['programs_bytes']
    prompt,tensors,events=fp8_context(prompt_inventory,linear_variants=True);graphs=source_graphs(events,linear_variants=True)
    launches={(n['pid'],n.get('function'),n['name']):n for n in prompt['launches'] if len(n.get('module_paths',[]))==1}
    logical={(t['pid'],t['function'],t['name']):t['arguments'] for t in prompt['triton']}
    def ensure(module,name,node,args):
        nonlocal cursor
        path=Path(module).resolve(strict=True);blob=path.read_bytes();sections=elf_sections(path)[0]
        if parameter_layout(sections,name)!=[(p['index'],p['offset'],p['size']) for p in node['parameters']]:raise ValueError('Extension graph/ELF parameter layout differs: '+name)
        op,facts=specializations.facts(node,args,[])
        m=next((m for m in modules if m['blob']==blob),None)
        if m is None:
            at=native_image.align(cursor);cursor=at+len(blob);m=dict(offset=layout['programs_offset']+at,bytes=len(blob),blob=blob,index=max((m['index'] for m in modules),default=-1)+1)
            m['source']=str(path);modules.append(m);additions.append(dict(m,relative_offset=at))
        found=next((i for i,p in enumerate(programs) if p['offset']==m['offset'] and p['bytes']==m['bytes'] and p['entry']==name),None)
        if found is not None:
            if found not in record_by_program or specializations.RECORD.unpack(record_by_program[found])[0]!=specializations.OPS.index(op):raise ValueError('Original entry has another compiled operation identity')
            return found
        program=len(programs);programs.append(dict(role='kernel/'+str(program),entry=name,offset=m['offset'],bytes=m['bytes'],module_index=m['index'],origin=path.parent.parent.name+'/'+path.name,function_only=False))
        raw=specializations.pack_record(program,op,[*node['grid'],*node['block'],node['dynamic_shared']],facts);records.append(raw);record_by_program[program]=raw
        return program
    def witnessed(module,name,graph_rows=graphs,launch_rows=launches,logical_rows=logical):
        for graph in graph_rows:
            for node in graph['nodes']:
                if node.get('type')!=0 or node.get('name')!=name:continue
                key=(graph['pid'],node['function'],name);launch=launch_rows[key]
                source=Path(launch['module_paths'][0]);selected=Path(module)
                if source.resolve()==selected.resolve()or source.read_bytes()==selected.read_bytes():return node,logical_rows.get(key)
        raise ValueError('Missing original prompt graph entry: '+name)
    for path,kind in banks:
        context={}
        bank_report=json.loads(Path(path).with_suffix('.json').read_text())
        if bank_report.get('format')=='modelos-qwen35-fp8-graph-source-v1':
            source=json.loads(Path(bank_report['inventory']).read_text());root=Path(source['run'])
            source_events=[json.loads(line)for p in root.glob('graphs-*.jsonl')for line in p.open()]
            context=dict(graph_rows=source_graphs(source_events),
                launch_rows={(n['pid'],n.get('function'),n['name']):n for n in source['launches']if len(n.get('module_paths',[]))==1},
                logical_rows={(n['pid'],n['function'],n['name']):n['arguments']for n in source['triton']})
        for t in image.template_inputs(path,kind):
            node,args=witnessed(t['module'],t['entry'],**context);program=ensure(t['module'],t['entry'],node,args)
            shape=list(struct.unpack_from('<3I',t['frame'],16 if kind in (3,4) else 32))
            select_template(templates,dict(kind=kind,program=program,shape=shape,frame=t['frame']))
    # Prefill BA linears have different original library entries and BF16
    # partial counts from the decode16 entry already in the Image.
    for graph in graphs:
        for node in graph['nodes']:
            name=node.get('name','')
            tensor='cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x64_64x3_tn_align8' in name
            wmma='cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_128x2_tn_align8' in name
            if not(tensor or wmma):continue
            raw=packed(node['parameters']);weight=struct.unpack_from('<Q',raw,352 if tensor else 288)[0]
            if not any(t['address']==weight and t['name'].endswith('.linear_attn.in_proj_ba.weight') for t in tensors['tensors']):continue
            key=(graph['pid'],node['function'],name);launch=launches[key]
            ensure(launch['module_paths'][0],name,node,logical.get(key))
    gdn=json.loads(Path(gdn_inventory).read_text())
    # A multi-query prompt must use the original MaskMode1/tile64 Program.
    # The previous decode MaskMode0/tile16 Program remains the decode factory.
    for node in gdn['launches']:
        name=node.get('name','')
        if 'BatchPrefillWithPagedKVCacheKernel' in name and 'MaskModeE1' in name:
            ensure(node['module_paths'][0],name,node,None);break
    else:raise ValueError('Missing original causal prefill attention entry')
    _,prefill_report=prefill.decode(gdn_inventory)
    for c in prefill_report['cases']:
        n=next(n for n in gdn['launches'] if n['name']==c['name'] and n['phase']==c['phase'] and c['module'] in n['module_paths'])
        t=next(t for t in gdn['triton'] if (t['pid'],t['function'],t['name'],t['phase'])==(n['pid'],n['function'],n['name'],c['phase']))
        ensure(c['module'],c['name'],n,t['arguments'])
    _,qkv=prefill_qkv.decode(prompt['run'])
    qkv_module=next(m['module'] for m in qkv['modules'] if m['name']==prefill_qkv.NAME)
    for graph in events:
        if graph['event']=='graph_nodes' and graph['phase']==qkv['cases'][0]['phase']:
            n=next(n for n in graph['nodes'] if n.get('name')==prefill_qkv.NAME);a=logical[(graph['pid'],n['function'],n['name'])];ensure(qkv_module,n['name'],n,a);break
    else:raise ValueError('Missing original materialization graph')
    updated=assemble_metadata(schema,templates,records);delta=max(0,native_image.align(meta['offset']+len(updated))-layout['rope_offset'])
    rope=(layout['rope_offset'],layout['rope_offset']+layout['rope_bytes']);relocate_metadata(updated,rope,delta)
    nl=new['layout'];nl['weights_bytes']+=delta;nl['rope_offset']+=delta;nl['programs_offset']+=delta;nl['programs_bytes']=native_image.align(cursor)
    for t in nl['tensors']:
        if t['name']==image.META_NAME:t.update(bytes=len(updated),inline_bytes=updated.hex())
        elif rope[0]<=t['offset'] and t['offset']+t['bytes']<=rope[1]:t['offset']+=delta
        elif t['offset']<rope[1] and rope[0]<t['offset']+t['bytes']:raise ValueError('Common tensor straddles rotary bank')
    for p in programs:p['offset']+=delta
    new['inputs']['program_sources']=[dict(entry=p['entry'],module=next(m['source'] for m in modules if m['offset']+delta==p['offset'] and m['bytes']==p['bytes'])) for p in programs]
    new['hybrid_metadata'].update(bytes=len(updated),inline_bytes=len(updated),templates=len(templates),compiled_records=len(records))
    new['inputs']['prefill_extension']=dict(gdn_inventory=str(Path(gdn_inventory).resolve()),prompt_inventory=str(Path(prompt_inventory).resolve()),banks=[dict(path=str(Path(p).resolve()),kind=k) for p,k in banks])
    nl['bytes']=native_image.align(nl['programs_offset']+nl['programs_bytes']);page,directory_data,info=native_descriptor.publication(new,native_image.transport_header(new))
    nl['bytes']=info['image_bytes'];new['payload']['bytes']=info['image_bytes'];new['runtime_descriptor'].update(offset=info['offset'],bytes=info['bytes'])
    report=dict(format='modelos-qwen35-prefill-extension-v1',image=str(directory/'image.bin'),old_image_bytes=old['payload']['bytes'],image_bytes=info['image_bytes'],metadata_offset=meta['offset'],old_metadata_bytes=meta['bytes'],metadata_bytes=len(updated),
        original_programs=len(layout['programs']),programs=len(programs),new_programs=len(programs)-len(layout['programs']),compiled_records=len(records),old_compiled_records=old_records,templates=len(templates),new_modules=len(additions),module_bytes=sum(m['bytes'] for m in additions),
        tail_source=layout['rope_offset'],tail_destination=nl['rope_offset'],tail_bytes=layout['programs_offset']+layout['programs_bytes']-layout['rope_offset'],tail_shift=delta,directory_offset=info['offset'],directory_bytes=len(directory_data),
        moved_tensor_views=sum(rope[0]<=t['offset']<rope[1] for t in layout['tensors']) if delta else 0,coalesced_weights=[t['name'] for t in layout['tensors'] if rope[0]<=t['offset']<rope[1] and '.rotary_emb.' not in t['name']],
        boundary='Same-Image extension; existing Program IDs and primary weight-bank offsets fixed, entire rotary/code tail and coalesced tensor aliases move together. Original entry/template metadata only; no parallel serving, GPU activation/inference or performance qualification')
    return new,page,directory_data,bytes(updated),additions,report

def publish(directory,prepared):
    manifest,page,descriptor,schema,modules,report=prepared;directory=Path(directory)
    with (directory/'image.bin').open('r+b') as stream:
        stream.seek(0);stream.write(bytes(8));stream.flush();os.fsync(stream.fileno())
        report['tail_copy']=move_forward(stream,report['tail_source'],report['tail_destination'],report['tail_bytes'])
        stream.seek(report['metadata_offset']);stream.write(schema)
        cursor=report['tail_destination']+report['tail_bytes']
        for m in modules:
            at=manifest['layout']['programs_offset']+m['relative_offset'];stream.seek(cursor);stream.write(bytes(at-cursor));stream.write(m['blob']);cursor=stream.tell()
        stream.seek(cursor);stream.write(bytes(report['directory_offset']-cursor))
        stream.seek(report['directory_offset']);stream.write(descriptor);stream.write(bytes(report['image_bytes']-stream.tell()));stream.truncate(report['image_bytes'])
        native_image.verify_program_payload(stream,manifest['layout']['programs'],report['image_bytes']);stream.flush();os.fsync(stream.fileno())
        stream.seek(0);stream.write(page);stream.flush();os.fsync(stream.fileno());native_descriptor.read_published(manifest,stream)
    (directory/'image.json').write_text(json.dumps(manifest,indent=2)+'\n')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path);p.add_argument('--gdn-inventory',type=Path,required=True);p.add_argument('--prompt-inventory',type=Path,required=True)
    p.add_argument('--fp4-bank',type=Path,action='append',default=[]);p.add_argument('--fp8-bank',type=Path,action='append',default=[]);p.add_argument('--nvjet-bank',type=Path,action='append',default=[])
    p.add_argument('--fp4-quant-bank',type=Path,action='append',default=[])
    p.add_argument('--receipt',type=Path,required=True);p.add_argument('--dry-run',action='store_true');a=p.parse_args()
    with build_locks(paths['build'],exclusive=not a.dry_run):
        prepared=prepare(a.directory,a.gdn_inventory,a.prompt_inventory,[(v,1) for v in a.fp4_bank]+[(v,2) for v in a.fp8_bank]+[(v,3) for v in a.nvjet_bank]+[(v,4) for v in a.fp4_quant_bank]);manifest,page,descriptor,schema,_,report=prepared
        a.receipt.mkdir(parents=True,exist_ok=False)
        _,_,records=metadata_parts(schema);bank=specializations.HEADER.pack(b'MOSSPC01',1,len(records))+b''.join(records)
        (a.receipt/'compiled.bin').write_bytes(bank)
        manifest['inputs']['base_specializations']=manifest['inputs'].get('specializations')
        manifest['inputs']['specializations']=str((a.receipt/'compiled.bin').resolve())
        seen=set()
        with (a.receipt/'programs.tsv').open('x') as f:
            for p,source in zip(manifest['layout']['programs'],manifest['inputs']['program_sources']):
                key=(p['offset'],p['bytes'])
                if key in seen:continue
                seen.add(key);path=source['module']
                if '\t' in path or '\n' in path:raise ValueError('Original source path cannot be represented in TSV')
                f.write('%d\t%d\t%s\n'%(p['offset']-manifest['layout']['programs_offset'],p['bytes'],path))
        for name,data in [('header.bin',page),('directory.bin',descriptor),('schema.bin',schema)]:(a.receipt/name).write_bytes(data)
        (a.receipt/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');(a.receipt/'plan.json').write_text(json.dumps(report,indent=2)+'\n')
        if not a.dry_run:
            inode=(a.directory/'image.bin').stat().st_ino;publish(a.directory,prepared)
            report['source_inode']=inode;report['published_inode']=(a.directory/'image.bin').stat().st_ino
            (a.receipt/'publication.json').write_text(json.dumps(dict(report,published=True),indent=2)+'\n')
        print(json.dumps(dict(report,published=not a.dry_run)))
if __name__=='__main__':main()
