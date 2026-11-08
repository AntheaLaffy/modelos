#!/usr/bin/env python3
"""Materialize actual Flash-Next program objects without weight-bank shadows.

Keep whole linked program allocations and every original GPU alias. This is
an Image input, not a proof of transitive data/parameter binding or inference.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import struct

ROOT = Path(__file__).resolve().parents[2]


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def prepare(run, disk, output):
    run, disk, output = Path(run), Path(disk), Path(output)
    if output.exists():
        raise ValueError("Program Image output already exists: " + str(output))
    if not output.is_absolute() or not output.resolve().is_relative_to('/workspaces') or output.resolve().is_relative_to(ROOT):
        raise ValueError("Program Image outputs belong outside the source tree under /workspaces")
    sys.path.insert(0, str(ROOT / 'serve/gpu-l1'))
    reader = module('strata_program_reader', ROOT / 'serve/core/strata-image-reader.py')
    contract = module('strata_program_contract', ROOT / 'serve/core/strata-qmd-contract.py')
    packets = module('strata_program_packets', ROOT / 'serve/kernels/image-stream.py')
    decoder = module('strata_program_decoder', ROOT / 'serve/gpu-l1/normalize.py')
    banks, entries = {}, set()
    global_references = []
    global_allocations = set()
    output.mkdir(parents=True)
    payload = output / 'programs.bin'
    # The incomplete marker remains if admission fails; consumers require image.json.
    with payload.open('wb') as data:
        for template, filename in [('decode', 'strata-stream.json'), ('prefill', 'strata-stream-prefill.json')]:
            stream = json.loads((run / 'capture' / filename).read_text())
            with reader.ImageReader(run, stream['before'], disk=disk) as pre, reader.ImageReader(run, stream['after'], disk=disk) as post:
                seen, _, _ = contract.admit(stream, pre, post, packets, decoder)
                used = set()
                for _, qmd in seen:
                    value = int.from_bytes(qmd, 'little')
                    bits = lambda hi, lo: (value >> lo) & ((1 << (hi-lo+1))-1)
                    program = (bits(1055,1024) | (bits(1076,1056)<<32)) << 4
                    if not program:
                        continue
                    allocation, offset = pre.gpu_binding(program, 128)
                    entries.add((allocation, offset, program))
                    used.add(allocation)
                    # CUDA's CB4 module-global pointer table names data
                    # allocations which belong to the linked program too.
                    # No QMD entry has to start in those data allocations.
                    if bits(1872,1872):
                        cb4=(bits(1631,1600)|(bits(1650,1632)<<32))<<6
                        cb4_bytes=bits(1663,1651)<<4
                        if cb4_bytes:
                            table=pre.gpu(cb4,cb4_bytes)
                            for slot in range(0,len(table)-7,8):
                                pointer=struct.unpack_from('<Q',table,slot)[0]
                                if not pointer:continue
                                try:target,global_offset=pre.gpu_binding(pointer,1)
                                except StopIteration:continue
                                storage=pre.plan['allocations'][target]
                                # Dedicated device allocations only. Never
                                # materialize a host expert bank or GPU cache.
                                if storage['cls']!=0x40 or storage['size']>32<<20:continue
                                used.add(target);global_allocations.add(target)
                                reference=dict(template=template,program=program,cb4=cb4,
                                    slot=slot,pointer=pointer,allocation=target,offset=global_offset)
                                if reference not in global_references:global_references.append(reference)
                for allocation in sorted(used):
                    item = pre.plan['allocations'][allocation]
                    size = item['size']
                    # Program references must identify small dedicated code banks,
                    # never the huge routed expert cache or a host cold bank.
                    if size <= 0 or size > 32 << 20 or size & 4095:
                        raise ValueError('Program entry is not in a bounded dedicated bank')
                    aliases = [dict(va=m['va'], bytes=m['bytes'], offset=m['offset'])
                               for m in pre.plan['mappings'] if m['allocation']==allocation]
                    if not aliases or any(a['va']<=0 or a['bytes']<=0 or a['offset']<0 or
                        (a['va']|a['bytes']|a['offset']) & 4095 or
                        a['va']+a['bytes']>1<<47 or a['offset']+a['bytes']>size for a in aliases):
                        raise ValueError('Invalid program-bank aliases')
                    fresh = allocation not in banks
                    start = data.tell() if fresh else banks[allocation]['source_offset']
                    if not fresh and (banks[allocation]['bytes'] != size or banks[allocation]['aliases'] != aliases):
                        raise ValueError('Program geometry changes between templates')
                    reference_changed=0
                    for at in range(0,size,65536):
                        n = min(65536,size-at)
                        block = pre.read(allocation,at,n)
                        after=post.read(allocation,at,n)
                        reference_changed+=sum(a!=b for a,b in zip(block,after))
                        if fresh:
                            data.write(block)
                        else:
                            # Compare in bounded chunks against the first template.
                            with payload.open('rb') as prior:
                                data.flush(); prior.seek(start+at)
                                version_changed=sum(a!=b for a,b in zip(prior.read(n),block))
                                banks[allocation]['template_mismatched_bytes']=banks[allocation].get('template_mismatched_bytes',0)+version_changed
                    if fresh:
                        banks[allocation] = dict(allocation=allocation, kind='program', bytes=size,
                            source_offset=start, aliases=aliases, checked_templates=[template],
                            role='code-and-linked-data', reference_mismatched_bytes=0)
                    else:
                        banks[allocation]['checked_templates'].append(template)
                    banks[allocation]['reference_mismatched_bytes']+=reference_changed
    # A single resident program Image must also preserve banks not referenced
    # by one template: do not combine incompatible prefill/decode versions.
    with payload.open('rb') as stored:
        for template, filename in [('decode','strata-stream.json'),('prefill','strata-stream-prefill.json')]:
            stream=json.loads((run/'capture'/filename).read_text())
            with reader.ImageReader(run,stream['before'],disk=disk) as pre, reader.ImageReader(run,stream['after'],disk=disk) as post:
                for allocation, bank in sorted(banks.items()):
                    if template in bank['checked_templates']:
                        continue
                    for at in range(0,bank['bytes'],65536):
                        n=min(65536,bank['bytes']-at)
                        stored.seek(bank['source_offset']+at)
                        block=stored.read(n)
                        before=pre.read(allocation,at,n);after=post.read(allocation,at,n)
                        bank['reference_mismatched_bytes']=bank.get('reference_mismatched_bytes',0)+sum(a!=b for a,b in zip(block,before))+sum(a!=b for a,b in zip(block,after))
                    bank['checked_templates'].append(template)
                for bank in banks.values():
                    bank['checked_templates'].sort()
    commit = subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()
    manifest = dict(format='modelos-strata-program-objects-v1', model='Qwen3.8-Flash-Next IQ3_S',
        producer_commit=commit, source_run=str(run), source_pack=str(disk.resolve(strict=True)),
        payload='programs.bin', payload_bytes=payload.stat().st_size,
        objects=[banks[k] for k in sorted(banks)],
        entries=[dict(allocation=a,offset=o,va=v) for a,o,v in sorted(entries)],
        global_allocations=sorted(global_allocations), global_references=global_references,
        boundary='Actual retained whole linked program banks and aliases, equal before/after both source templates; no GPU mapping/launch, mutable data/callee closure or full model forward proof')
    (output/'image.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest


def prepare_controls(run, disk, output):
    """Version driver CB backings separately from fresh model initialization.

    Derive the complete set from enabled CB descriptors of all reachable QMDs.
    Reject ANY engine-owned CUDA/VMM range in a proposed driver bank, including
    allocations first seen after model initialization. These are observed
    driver templates, not immutable model tensors or a fresh forward proof.
    """
    run, disk, output = Path(run), Path(disk), Path(output)
    if output.exists() or not output.is_absolute() or not output.resolve().is_relative_to('/workspaces') or output.resolve().is_relative_to(ROOT):
        raise ValueError('Use a new driver-control output under /workspaces')
    sys.path.insert(0, str(ROOT / 'serve/gpu-l1'))
    reader = module('strata_control_reader', ROOT / 'serve/core/strata-image-reader.py')
    contract = module('strata_control_contract', ROOT / 'serve/core/strata-qmd-contract.py')
    packets = module('strata_control_packets', ROOT / 'serve/kernels/image-stream.py')
    decoder = module('strata_control_decoder', ROOT / 'serve/gpu-l1/normalize.py')
    image = json.loads((run / 'capture/image.json').read_text())
    plan = json.loads((run / 'capture/native-plan.json').read_text())
    templates, used = [], set()
    for name, filename in [('decode', 'strata-stream.json'), ('prefill', 'strata-stream-prefill.json')]:
        stream = json.loads((run / 'capture' / filename).read_text())
        bindings = set()
        with reader.ImageReader(run, stream['before'], disk=disk) as pre, reader.ImageReader(run, stream['after'], disk=disk) as post:
            qmds, _, _ = contract.admit(stream, pre, post, packets, decoder)
            for _, qmd in qmds:
                number = int.from_bytes(qmd, 'little')
                bits = lambda hi, lo: (number >> lo) & ((1 << (hi-lo+1))-1)
                for cb in range(8):
                    if not bits(1856+cb*4, 1856+cb*4):
                        continue
                    address = (bits(1375+cb*64, 1344+cb*64) | (bits(1394+cb*64, 1376+cb*64) << 32)) << 6
                    size = bits(1407+cb*64, 1395+cb*64) << 4
                    if not address or not size:
                        raise ValueError('Invalid enabled constant buffer')
                    allocation, offset = pre.gpu_binding(address, size)
                    used.add(allocation); bindings.add((cb, allocation, offset, size, address))
        templates.append(dict(name=name, before=stream['before'], after=stream['after'], qmds=len(qmds),
            constant_buffers=[dict(cb=c, allocation=a, offset=o, bytes=n, va=v) for c,a,o,n,v in sorted(bindings)]))
    # Allocation identities alone do not establish byte ownership. Check the
    # complete model ownership history against every CPU and GPU alias.
    model_ranges = [r for ranges in image['model_memory'].values() for r in ranges]
    objects = []
    for allocation in sorted(used):
        item = plan['allocations'][allocation]; size = item['size']
        aliases = [dict(va=m['va'], bytes=m['bytes'], offset=m['offset']) for m in plan['mappings'] if m['allocation']==allocation]
        if not size or size & 4095 or not aliases or any(a['offset'] or a['bytes']!=size or not a['va'] or a['va']&4095 or a['va']+size>1<<47 for a in aliases):
            raise ValueError('Driver control bank needs an exact backing view')
        for r in model_ranges:
            intervals = [(item['cpu'], size)] if r['host'] and item['cls']==0x3e else [(a['va'], a['bytes']) for a in aliases] if not r['host'] else []
            if any(lo<r['address']+r['bytes'] and r['address']<lo+n for lo,n in intervals):
                raise ValueError('Driver control backing contains model-owned bytes')
        objects.append(dict(allocation=allocation, kind='driver-control', bytes=size, aliases=aliases))
    output.mkdir(parents=True); payload=output/'controls.bin'
    with payload.open('wb') as data:
        for template in templates:
            versions=[]
            with reader.ImageReader(run, template['before'], disk=disk) as pre, reader.ImageReader(run, template['after'], disk=disk) as post:
                for obj in objects:
                    allocation=obj['allocation']; start=data.tell(); changed=0
                    for at in range(0,obj['bytes'],65536):
                        n=min(65536,obj['bytes']-at); block=pre.read(allocation,at,n)
                        after=post.read(allocation,at,n); changed+=sum(a!=b for a,b in zip(block,after))
                        data.write(block)
                    versions.append(dict(allocation=allocation, source_offset=start, bytes=obj['bytes'], before_after_changed_bytes=changed))
            template['versions']=versions
    result=dict(format='modelos-strata-driver-control-objects-v1',model='Qwen3.8-Flash-Next IQ3_S',
        producer_commit=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
        source_run=str(run),source_pack=str(disk.resolve(strict=True)),payload='controls.bin',payload_bytes=payload.stat().st_size,
        objects=objects,templates=templates,
        boundary='Observed per-template nonmodel driver-control backing versions; all engine CUDA/VMM ownership excluded; GPU writes and live parameters NOT reconstructed or executed; no full forward')
    (output/'image.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def prepare_graphs(run, disk, output):
    """Serialize the actual closed graphs as inputs to the canonical GPU port.

    QMDs are versioned at their real publication by the existing admission.
    Preserve opaque PB/CB/program/data words. Do not turn driver writes into
    model initialization or assert that channels/late scratch are bound.
    """
    import struct
    run, disk, output = Path(run), Path(disk), Path(output)
    if output.exists() or not output.is_absolute() or not output.resolve().is_relative_to('/workspaces') or output.resolve().is_relative_to(ROOT):
        raise ValueError('Use a new graph input directory under /workspaces')
    sys.path.insert(0, str(ROOT / 'serve/gpu-l1'))
    reader=module('graph_input_reader',ROOT/'serve/core/strata-image-reader.py')
    contract=module('graph_input_contract',ROOT/'serve/core/strata-qmd-contract.py')
    packets=module('graph_input_packets',ROOT/'serve/kernels/image-stream.py')
    decoder=module('graph_input_decoder',ROOT/'serve/gpu-l1/normalize.py')
    image=json.loads((run/'capture/image.json').read_text())
    output.mkdir(parents=True);templates=[]
    with (output/'graphs.bin').open('wb') as data:
        for name, filename in [('decode','strata-stream.json'),('prefill','strata-stream-prefill.json')]:
            stream=json.loads((run/'capture'/filename).read_text())
            with reader.ImageReader(run,stream['before'],disk=disk) as pre, reader.ImageReader(run,stream['after'],disk=disk) as post:
                seen, releases, fences=contract.admit(stream,pre,post,packets,decoder)
                # Exact intervals, not a blanket bank-level prohibition:
                # CUDA data can share a backing with adjacent driver metadata.
                owned={}
                for obj in image['model_memory'][stream['before']]:
                    intervals=[]
                    if obj['host']:
                        for n,a in enumerate(pre.plan['allocations']):
                            if a['cls']!=0x3e:continue
                            lo=max(obj['address'],a['cpu']);hi=min(obj['address']+obj['bytes'],a['cpu']+a['size'])
                            if lo<hi:intervals.append((lo,hi));owned.setdefault(n,[]).append((lo-a['cpu'],hi-a['cpu']))
                    else:
                        for m in pre.plan['mappings']:
                            lo=max(obj['address'],m['va']);hi=min(obj['address']+obj['bytes'],m['va']+m['bytes'])
                            if lo<hi:intervals.append((lo,hi));owned.setdefault(m['allocation'],[]).append((m['offset']+lo-m['va'],m['offset']+hi-m['va']))
                    cursor=obj['address']
                    for lo,hi in sorted(intervals):
                        if lo>cursor:raise ValueError('Unbound model ownership interval')
                        cursor=max(cursor,hi)
                    if cursor!=obj['address']+obj['bytes']:raise ValueError('Incomplete model ownership coverage')
                sources=sorted(seen);addresses=[address for address,qmd in sources]
                if len(set(addresses))!=len(addresses):
                    raise ValueError('QMD address needs publication-specific versions')
                data.write(bytes((-data.tell())%8))
                qmd_offset=data.tell()
                for address,qmd in sources:
                    if len(qmd)!=384:raise ValueError('Invalid admitted QMD size')
                    data.write(struct.pack('<Q',address));data.write(qmd)
                publications=[]
                identities={a['old_memory']:n for n,a in enumerate(pre.plan['allocations']) if a['old_memory']}
                for work, launches in [(0,stream['setups']),(1,stream['launches'])]:
                    for launch in launches:
                        writes=[];push=[]
                        for w in launch['writes']:
                            allocation=identities[w['memory']]
                            if w['offset']<0 or w['bytes']<=0 or w['bytes']>pre.plan['allocations'][allocation]['size']-w['offset']:
                                raise ValueError('Invalid driver-write interval')
                            if w['source']<0 or w['bytes']>len(pre.raw)-w['source']:
                                raise ValueError('Invalid driver journal source')
                            if any(w['offset']<hi and lo<w['offset']+w['bytes'] for lo,hi in owned.get(allocation,[])):
                                raise ValueError('Graph driver write would import model-owned state')
                            start=data.tell();left=w['bytes'];position=w['source']
                            while left:
                                n=min(left,65536);block=pre.raw[position:position+n]
                                if len(block)!=n:raise ValueError('Truncated driver journal source')
                                data.write(block);position+=n;left-=n
                            writes.append(dict(allocation=allocation,offset=w['offset'],bytes=w['bytes'],source_offset=start))
                        for entry in launch['entries']:
                            block=bytes.fromhex(entry['bytes'])
                            if not block or len(block)%4 or len(block)//4>=1<<21:
                                raise ValueError('Invalid native-port pushbuffer size')
                            start=data.tell();data.write(block)
                            push.append(dict(source_offset=start,bytes=len(block)))
                        if not push:raise ValueError('Publication has no actual command bytes')
                        channel=launch['channel'];completion=launch['completion']
                        if not 0<channel<1<<32 or not completion.get('va') or len(bytes.fromhex(completion['before']))!=16:
                            raise ValueError('Missing original native completion contract')
                        allocation,offset=pre.gpu_binding(completion['va'],16)
                        publications.append(dict(seq=launch['seq'],work=work,channel=channel,
                            token=launch['token'],previous=launch['previous'],put=launch['put'],
                            completion=dict(completion,allocation=allocation,offset=offset),writes=writes,push=push))
                templates.append(dict(name=name,before=stream['before'],after=stream['after'],qmds=len(sources),
                    qmd_offset=qmd_offset,qmd_stride=392,publications=publications,
                    model_releases=[dict(va=va,width=width) for va,width in sorted(releases.items())],
                    model_fences=[fences[va] for va in sorted(fences)]))
    result=dict(format='modelos-strata-graph-inputs-v1',model='Qwen3.8-Flash-Next IQ3_S',
        producer_commit=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
        source_run=str(run),source_pack=str(disk.resolve(strict=True)),payload='graphs.bin',payload_bytes=(output/'graphs.bin').stat().st_size,
        templates=templates,boundary='Actual opaque publication/QMD/journal inputs and independently observed model releases; canonical channel binding, driver-write safety, late scratch/parameters and execution NOT proved; no full forward')
    (output/'image.json').write_text(json.dumps(result,indent=2)+'\n');return result


def prepare_live_bindings(graphs, kernel_object, output):
    """Admit a live GPU residency view from the complete production ABI.

    Derive the nine arguments from the source CUDA ELF, match every host
    output role and geometry, then match ALL512 slots to the independent
    per-layer placement record. Never infer a table from integer patterns.
    This establishes typed data bindings, not runtime SASS code identity.
    """
    import struct
    graphs, kernel_object, output = Path(graphs), Path(kernel_object), Path(output)
    if output.exists() or not output.is_absolute() or not output.resolve().is_relative_to('/workspaces') or output.resolve().is_relative_to(ROOT):
        raise ValueError('Use a new live binding input directory under /workspaces')
    m=json.loads((graphs/'image.json').read_text())
    if m.get('format')!='modelos-strata-graph-inputs-v1' or m['payload']!='graphs.bin':
        raise ValueError('Live bindings require actual admitted graphs')
    inventory=module('live_binding_elf',ROOT/'serve/kernels/inventory.py')
    host,_=inventory.elf_sections(kernel_object)
    fatbin=host['.nv_fatbin']['data'];at=fatbin.find(b'\x7fELF')
    if at<0:raise ValueError('Source object has no uncompressed CUDA ELF')
    output.mkdir(parents=True);cubin=output/'source-kernel.cubin';cubin.write_bytes(fatbin[at:])
    sections,_=inventory.elf_sections(cubin)
    names=[name[6:] for name in sections if name.startswith('.text.') and 'doorbell_publish_res_kernel' in name]
    if len(names)!=1:raise ValueError('Ambiguous production doorbell source ABI')
    kernel=names[0];layout=inventory.parameter_layout(sections,kernel)
    if [p[0] for p in layout]!=list(range(9)) or [p[2] for p in layout]!=[8,8,8,4,4,4,8,8,8]:
        raise ValueError('Unrecognized nine-argument doorbell ABI')
    argument_bytes=max(offset+size for _,offset,size in layout)
    run=Path(m['source_run']);image=json.loads((run/'capture/image.json').read_text())
    plan=json.loads((run/'capture/native-plan.json').read_text());roles={}
    for r in image['host_roles']:
        if r['name'].startswith('src/core/verify.cpp:'):
            name=r['name'].split(':')[-1]
            if name in roles:raise ValueError('Ambiguous live host role')
            roles[name]=r['cpu']
    outputs=tuple(roles[name] for name in ('h_x_','h_ids_','h_seq_'))
    slots_to_layer={tuple(e['slot'] for e in layer['experts']):i for i,layer in enumerate(plan['tier_map'])}
    if len(slots_to_layer)!=48 or any(len(slots)!=512 for slots in slots_to_layer):
        raise ValueError('Placement record needs48 unique512-expert layers')
    reader=module('live_binding_reader',ROOT/'serve/core/strata-image-reader.py')
    templates=[];bases=set();programs=set();bindings=set()
    with (graphs/'graphs.bin').open('rb') as source:
        for t in m['templates']:
            found=[];cb_seen=set();source.seek(t['qmd_offset'])
            descriptors=[struct.unpack('<Q96I',source.read(392)) for _ in range(t['qmds'])]
            with reader.ImageReader(run,t['before'],disk=m['source_pack']) as pre,reader.ImageReader(run,t['after'],disk=m['source_pack']) as post:
                for qmd,*words in descriptors:
                    q=int.from_bytes(struct.pack('<96I',*words),'little');bits=lambda hi,lo:(q>>lo)&((1<<(hi-lo+1))-1)
                    if not bits(1856,1856):continue
                    va=(bits(1375,1344)|(bits(1394,1376)<<32))<<6;size=bits(1407,1395)<<4
                    if (va,size) in cb_seen:continue
                    cb_seen.add((va,size));data=pre.gpu(va,size)
                    for base in range(0,len(data)-argument_bytes+1,8):
                        args=[int.from_bytes(data[base+offset:base+offset+n],'little') for _,offset,n in layout]
                        if args[3]!=512 or args[4] not in (2560,20480) or args[5]!=args[4]//2560*10 or tuple(args[6:9])!=outputs:continue
                        if pre.gpu(args[2],2048)!=post.gpu(args[2],2048):raise ValueError('Residency changed inside source graph')
                        slots=struct.unpack('<512i',pre.gpu(args[2],2048));layer=slots_to_layer.get(slots)
                        if layer is None:raise ValueError('Typed kernel residency differs from independent placement')
                        address=args[2]-layer*2048;binding=pre.gpu_binding(address,48*2048)
                        if binding!=post.gpu_binding(address,48*2048):raise ValueError('Residency mapping changes between checkpoints')
                        program=(bits(1055,1024)|(bits(1076,1056)<<32))<<4
                        bases.add(address);bindings.add(binding);programs.add(program)
                        found.append(dict(layer=layer,qmd=qmd,program=program,cb0=va,param_base=base,rows=args[4]//2560,residency=args[2]))
            if len(found)!=48 or {r['layer'] for r in found}!=set(range(48)) or len({r['param_base'] for r in found})!=1:
                raise ValueError('Incomplete or ambiguous48-layer residency argument closure')
            templates.append(dict(name=t['name'],references=sorted(found,key=lambda r:r['layer'])))
    if {t['name'] for t in templates}!={'decode','prefill'} or len(bases)!=1 or len(bindings)!=1 or len(programs)!=1:
        raise ValueError('Both actual graph templates must share the same typed residency')
    allocation,offset=next(iter(bindings))
    result=dict(format='modelos-strata-live-bindings-v1',model=m['model'],producer_commit=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
        source_run=m['source_run'],source_pack=m['source_pack'],graphs=str(graphs),graph_producer_commit=m['producer_commit'],source_object=str(kernel_object),
        source_kernel=kernel,parameter_layout=layout,residency=dict(va=next(iter(bases)),bytes=48*2048,layers=48,experts=512,allocation=allocation,offset=offset),templates=templates,
        boundary='Complete typed nine-argument, host-role and48x512 slot-table closure on both original templates; NO SASS code identity, placement mutation, GPU execution or full Flash forward proof')
    (output/'image.json').write_text(json.dumps(result,indent=2)+'\n');return result


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--disk',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    m=prepare(a.run,a.disk,a.out)
    print(json.dumps(dict(objects=len(m['objects']),entries=len(m['entries']),bytes=m['payload_bytes'],boundary=m['boundary'])))
