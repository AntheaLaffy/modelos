"""Recover opaque GPFIFO submissions and resource bindings from an image recording."""
import json
from pathlib import Path
import struct
from array import array
from bisect import bisect_right


def method_packets(data):
    """Walk NVIDIA method-packet framing; payloads including QMDs stay opaque."""
    words=struct.unpack('<%dI'%(len(data)//4),data);at=0
    while at<len(words):
        header=words[at];opcode=header>>29;method=(header&0x1fff)*4;subchannel=(header>>13)&7
        if header==0:at+=1;continue
        if opcode==4:
            yield subchannel,method,(header>>16)&0x1fff
            at+=1;continue
        assert opcode in (1,3,5), ('Unsupported method packet',at,hex(header))
        count=(header>>16)&0x1fff
        assert at+1+count<=len(words), ('Truncated method packet',at,count,len(words))
        for i,value in enumerate(words[at+1:at+1+count]):
            address=method+4*(i if opcode==1 else min(i,1) if opcode==5 else 0)
            yield subchannel,address,value
        at+=1+count


def completion_packet(entries,copy_engine=False):
    """Read an existing compute or CE four-word semaphore, never emit one.

    Copy fields follow NVIDIA's clc6b5.h, inherited by BLACKWELL_DMA_COPY_B:
    SEMAPHORE_A/B/PAYLOAD and LAUNCH_DMA's release-four-words + SYS flush.
    """
    tail=bytes.fromhex(entries[-1]['bytes'])[-20:]
    if len(tail)==20:
        header,hi,lo,value,flags=struct.unpack('<5I',tail)
        if header==0x200426c0 and not flags&11:
            return dict(va=((hi&0x1ffffff)<<32)|lo,expected=value,flags=flags)
    if not copy_engine:return None
    fields={};completion=None
    for entry in entries:
        for channel,method,value in method_packets(bytes.fromhex(entry['bytes'])):
            current=fields.setdefault(channel,{})
            if method in(0x240,0x244,0x248):current[method]=value
            elif method==0x300 and(value>>3)&3==2:
                assert value&4 and not value&(1<<25),'CE completion requires SYS flush'
                assert all(field in current for field in(0x240,0x244,0x248)),'Incomplete CE semaphore'
                completion=dict(va=((current[0x240]&0x1ffff)<<32)|current[0x244],expected=current[0x248],flags=value)
    return completion


def fifo_acquires(entries):
    """Observe the driver's host-FIFO semaphore acquires, never emit one.

    NVC56F/NVC96F SEM_ADDR_LO/HI, SEM_PAYLOAD_LO/HI and SEM_EXECUTE
    describe an explicit dependency even when its producer QMD is not
    reachable through static QMD_SCHEDULE links (e.g. a CUDA graph dispatcher).
    """
    fields={};acquired=set()
    for entry in entries:
        for channel,method,value in method_packets(bytes.fromhex(entry['bytes'])):
            current=fields.setdefault(channel,{})
            if method in(0x5c,0x60,0x64,0x68):current[method]=value
            elif method==0x6c and(value&7)in(0,2,3):
                required=(0x5c,0x60,0x64,0x68)if value&(1<<24)else(0x5c,0x60,0x64)
                if not all(k in current for k in required):continue
                address=(current[0x5c]&0xfffffffc)|((current[0x60]&0x1ffffff)<<32)
                payload=current[0x64]|(current[0x68]<<32 if value&(1<<24)else 0)
                acquired.add((address,payload))
    return acquired


def graph_completions(image):
    """Observe GPU completion fields in copied QMDs, never rebuild their links.

    Match a GPU-written host counter across both captured prompts, excluding
    timestamps and queue-front-end counters. New captures bracket only engine
    work: the before snapshot's final state and the after snapshot's host entry
    state precede/follow it, excluding the checkpoint observer's CUDA copies.
    The expected reduction result is observed, not synthesized from a DAG.
    """
    import importlib.util
    spec=importlib.util.spec_from_file_location('image_state',Path(__file__).with_name('image-state.py'))
    state_reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(state_reader)
    before=next(s for s in image['checkpoints'] if s['label'].endswith('-before'))
    graph=before['label'].split('-g',1)[1].rsplit('-',1)[0]
    pairs=[]
    for s in image['checkpoints']:
        if s['label'].endswith('-g'+graph+'-before'):
            end=next(t for t in image['checkpoints'] if t['label']==s['label'][:-6]+'after')
            sampled=next(t for t in image['checkpoints'] if t['label']==s['label'].split('-g',1)[0]+'-sampled')
            pairs.append((s,end,sampled))
    # First CUDA replay may lazily upload opaque graph descriptors. The
    # recorded post-execution image contains those exact bytes as well.
    program=next(s for s in image['checkpoints'] if s['label']==before['label'][:-6]+'after')
    host={a['memory'] for a in program['allocations'] if a['cls']==0x3e}
    observer={a['memory']for a in program['imports']if a.get('observer_owned')}
    host.update(a['memory'] for a in program['imports']if a['memory']not in observer)
    targets=[(m['va'],m['va']+m['bytes']) for m in program['gpu_mappings'] if m['memory'] in host]
    targets += [(m['va'],m['va']+m['bytes']) for m in program['semaphore_pools']]
    targets.sort();starts=[a for a,b in targets]
    views={int(k):v for k,v in image['cpu_mappings'].items()};coverage={c['mapping']:c for c in program['coverage']}
    found,seen,scanned=[],set(),set()
    with Path(image['raw']).open('rb') as raw:
        for mapping in program['gpu_mappings']:
            if mapping['memory']in observer:continue
            if mapping['memory'] in scanned:continue
            scanned.add(mapping['memory'])
            ids=[i for i,v in views.items() if v.get('memory')==mapping['memory'] and i in coverage and v['bytes']>=mapping['offset']+mapping['bytes']]
            assert ids, ('No QMD search image',mapping)
            index=array('Q');index.frombytes(Path(coverage[ids[-1]]['index']).read_bytes())
            for offset in range(0,mapping['bytes'],4096):
                page=(mapping['offset']+offset)//4096;position=index[page]
                if not position:continue
                raw.seek(position);data=raw.read(4096)
                if page+1<len(index) and index[page+1]:raw.seek(index[page+1]);data+=raw.read(256)
                else:data+=bytes(256)
                for at in range(0,min(4096,mapping['bytes']-offset),128):
                    if offset+at+384>mapping['bytes']:break
                    # The same QMD-v5 release fields used by the existing L1 VM.
                    # clcec0qmd.h RELEASE_ENABLE(0), not CB0_VALID (bit 1856).
                    if data[at+58]>>4!=5 or not data[at+36]&1:continue
                    tx,ty,tz=struct.unpack_from('<HHB',data,at+136)
                    if not tx or not ty or not tz or tx*ty*tz>1024:continue
                    lo,hi,payload=struct.unpack_from('<IIQ',data,at+60)
                    address=lo|((hi&0x1ffffff)<<32)
                    if not address or address in seen:continue
                    target=bisect_right(starts,address)-1
                    if target<0 or address+8>targets[target][1]:continue
                    observations=[]
                    for a,b,c in pairs:
                        try:initial=state_reader.gpu_bytes(image,a,address,8)
                        except (AssertionError,StopIteration):initial=None
                        value=state_reader.gpu_bytes(image,b,address,8,host_entry=True)
                        final=state_reader.gpu_bytes(image,c,address,8,host_entry=True)
                        old=struct.unpack('<Q',initial)[0] if initial is not None else None
                        new=struct.unpack('<Q',value)[0]
                        if old==new or (old is not None and old>=2**32) or new>=2**32 or final!=value:break
                        observations.append(dict(phase=a['label'],va=address,before=initial.hex() if initial is not None else None,value=new))
                    if len(observations)==len(pairs):
                        found.append(dict(qmd=mapping['va']+offset+at,payload=payload,observations=observations));seen.add(address)
    assert found, 'No mechanically observed GPU graph-completion contract'
    return found


def rooted_completions(image,streams,contracts,state_reader,decoder):
    """Qualify retained descriptors by captured entry points, not pool contents.

    Observed CUDA graphs enter through a shaderless bootstrap or a kernel
    with a direct QMD_SCHEDULE/INVALIDATE_COPY_SCHEDULE link. Follow its
    original QMD-v5 links (clcec0qmd.h), without changing any bytes. Other explicitly uploaded QMDs retain their
    own release fences. An explicit driver FIFO acquire on the observed final
    counter also witnesses a producer outside the static QMD links. A later, unsubmitted helper in CUDA's retained pool is
    not a completion fence for this graph merely because its counter changes.
    """
    scopes={}
    def bits(data,hi,lo):return(int.from_bytes(data,'little')>>lo)&((1<<(hi-lo+1))-1)
    for phase in dict.fromkeys(s['phase']for s in streams if s['phase'].startswith('prompt-')):
        roots=[];inline=set();acquired=set()
        for s in streams:
            if s['phase']!=phase:continue
            acquired.update(fifo_acquires(s['entries']))
            for entry in s['entries']:
                for _,qmd,address in decoder.find_qmd(bytes.fromhex(entry['bytes']),any_geometry=True):
                    inline.add(address)
                    links=[bits(qmd,339+i*8,337+i*8)for i in range(2)if bits(qmd,336+i*8,336+i*8)]
                    if links and(bits(qmd,1076,1024)==0 or any(action in(1,3)for action in links)):
                        roots.append((address,qmd))
        after=phase[:-6]+'after'if phase.endswith('-before')else phase.split('-g',1)[0]+'-sampled'
        state=next(s for s in image['checkpoints']if s['label']==after)
        reached=set();queue=list(roots)
        while queue:
            address,qmd=queue.pop()
            if address in reached:continue
            reached.add(address)
            assert bits(qmd,471,468)==5,('Unsupported linked QMD',hex(address))
            for i in range(2):
                if bits(qmd,336+i*8,336+i*8):
                    child=bits(qmd,415+i*32,384+i*32)<<8
                    if child not in reached:queue.append((child,state_reader.gpu_bytes(image,state,child,384)))
        scopes[phase]=(inline,reached,bool(roots),acquired)
    selected=[]
    for contract in contracts:
        keep=[]
        for c in contract['observations']:
            if c['phase']not in scopes:continue
            inline,reached,has_root,acquired=scopes[c['phase']]
            explicit_acquire=(c['va'],c['value'])in acquired
            assert has_root or contract['qmd']in inline or explicit_acquire,('Need an observed graph chain entry',c['phase'])
            keep.append(contract['qmd']in inline or contract['qmd']in reached or explicit_acquire)
        assert keep and len(set(keep))==1,('Graph scope differs across captured requests',contract)
        if keep[0]:selected.append(contract)
    assert selected,'No rooted graph completion contract'
    print('IMAGE_ROOTED_COMPLETIONS',len(selected),'excluded unsubmitted pool descriptors',len(contracts)-len(selected),flush=True)
    return selected


def compile_streams(run):
    image = json.loads((run / 'image.json').read_text())
    labels=image.get('checkpoint_labels')
    def checkpoint_label(data,seq):
        label=data.decode()
        return labels.get(label,'ignored-%d-before'%seq) if labels is not None else label
    contracts=graph_completions(image)
    observed_addresses=sorted({c['va'] for contract in contracts for c in contract['observations']})
    views = {int(k): v for k, v in image['cpu_mappings'].items()}
    state = image['checkpoints'][0]
    host_memory = {a['memory'] for a in state['allocations']
                   if a['cls'] == 0x3e or struct.unpack_from('<I', bytes.fromhex(a['params']), 4)[0] == 13}
    host_memory.update(a['memory'] for a in state['imports'])
    observer_memory={a['memory']for a in state['imports']if a.get('observer_owned')}
    host_views = {i for i, v in views.items() if v.get('memory') in host_memory or (v['prot']&2 and 'memory' in v)}
    host_views.update(p['mapping'] for p in state['semaphore_pools'])
    pages, calls, channels, tokens, last_put = {}, {}, {}, {}, {}
    resources, controls, streams, first = [], [], [], {}
    pending_writes = []
    setup_updates, mixed_setup, bound = [], [], {}
    auxiliary, phase = False, 'setup'
    publication_mode=False
    # Decode only the CPU's MMIO store, never GPU program/QMD/parameter bytes.
    import importlib.util, sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[1] / 'gpu-l1'))
    spec = importlib.util.spec_from_file_location('store_decoder', Path(__file__).resolve().parents[1] / 'gpu-l1/normalize.py')
    decoder = importlib.util.module_from_spec(spec);spec.loader.exec_module(decoder)

    def observed(memory, offset, count):
        """True when a mapped host page already holds this memory range."""
        return any(v.get('memory') == memory and v['bytes'] >= offset+count and i in pages
                   for i, v in views.items())

    def memory_bytes(memory, offset, count):
        candidates = [i for i, v in views.items() if v.get('memory') == memory
                      and v['bytes'] >= offset+count and i in pages]
        assert candidates, ('Unobserved host memory', hex(memory), offset, count)
        # Ordinary driver CPU mappings precede checkpoint-only BAR aliases.
        identity = candidates[0]
        out = bytearray()
        while len(out) < count:
            page, within = divmod(offset, 4096)
            data = pages[identity].get(page)
            assert data is not None, ('Unobserved command page', identity, page)
            n = min(count-len(out), len(data)-within)
            assert n > 0
            out.extend(data[within:within+n]);offset += n
        return bytes(out)

    def gpu_bytes(va, count):
        mapping = next(m for m in state['gpu_mappings'] if m['va'] <= va and va+count <= m['va']+m['bytes'])
        return memory_bytes(mapping['memory'], mapping['offset']+va-mapping['va'], count)

    def channel_put(channel):
        return struct.unpack('<I', memory_bytes(channel['userd_memory'], channel['userd_offset']+0x8c, 4))[0]

    with Path(image['raw']).open('rb') as raw:
        while header := raw.read(56):
            start = raw.tell()-56
            magic, kind, seq, a, b, c, result, error, size = struct.unpack('<IIQQQQqII', header)
            assert magic == 0x31544c4d
            needed = kind in (1, 2, 7, 11, 12, 14, 27, 39) or (kind in (8, 19, 23) and b in host_views)
            if needed: data = raw.read(size)
            else: raw.seek(size, 1);data = b''
            if kind in (8, 19, 23) and b in host_views:
                previous=pages.get(b,{}).get(c//4096)
                pages.setdefault(b, {})[c//4096] = bytes(result) if kind == 19 else data
                if kind == 23 and not auxiliary and views[b].get('memory')not in observer_memory:
                    # Keep the complete activation image, and separately note
                    # changes since the preceding recorded page. Observer DMA
                    # changes otherwise become a spurious per-step reset plan.
                    active=[];begin=None
                    for at in range(0,size,8):
                        changed=previous is None or previous[at:at+8]!=data[at:at+8]
                        if changed and begin is None:begin=at
                        if begin is not None and(not changed or at+8>=size):
                            end=min(at+8,size)if changed else at;active.append([begin,end]);begin=None
                    pending_writes.append(dict(mapping=b, memory=views[b].get('memory'), offset=c,
                                               source=start+56, bytes=size,active=active))
            elif kind == 1:
                calls[seq] = dict(command=b&255, input={}, output={})
            elif kind in (11, 12):
                calls[seq]['input' if kind == 11 else 'output'][c] = data
            elif kind == 2:
                call = calls.pop(seq, None)
                if not call: continue
                top = call['output'].get(0, b'')
                if call['command'] == 0x2b and len(top) == 48 and struct.unpack_from('<I', top, 40)[0] == 0:
                    client, parent, handle, cls = struct.unpack_from('<4I', top)
                    params = call['input'].get(1, b'')
                    resources.append(dict(seq=seq, client=client, parent=parent, handle=handle, cls=cls, params=params.hex()))
                    if cls == 0xc96f:
                        assert len(params) == 376
                        channels[handle] = dict(handle=handle, parent=parent, fifo=struct.unpack_from('<Q',params,8)[0],
                                                entries=struct.unpack_from('<I',params,16)[0],
                                                userd_memory=struct.unpack_from('<I',params,36)[0],
                                                userd_offset=struct.unpack_from('<Q',params,72)[0])
                        last_put[handle] = 0
                elif call['command'] == 0x2a and len(top) == 32 and struct.unpack_from('<I', top, 28)[0] == 0:
                    client, obj, command = struct.unpack_from('<3I', top)
                    params, output = call['input'].get(3,b''), call['output'].get(3,b'')
                    controls.append(dict(seq=seq, client=client, object=obj, command=command, params=params.hex(), output=output.hex()))
                    if command == 0xc36f0108 and len(output) == 4:
                        tokens[struct.unpack('<I',output)[0]] = obj
            elif kind == 42:
                publication_mode=True
            elif kind == 39:
                auxiliary = bool(a)
            elif kind == 14:
                if auxiliary: continue
                offset=a-views[b]['cpu']
                publication=next((c for c in channels.values() if c['userd_memory']==views[b].get('memory') and c['userd_offset']+0x8c==offset),None)
                if publication_mode:
                    if not publication:continue
                    width,put=decoder.store_value(data)
                    assert width==4, ('Unsupported GP_PUT width',seq,width)
                    channel=publication;handle=channel['handle']
                    value=next(token for token,obj in tokens.items() if obj==handle)
                else:
                    width,value=decoder.store_value(data)
                    assert width==4 and offset==0x90, ('Unknown MMIO operation',seq,width,hex(a),hex(value))
                    assert value in tokens, ('Unknown work token',seq,hex(value))
                    handle=tokens[value];channel=channels[handle]
                    put=channel_put(channel)
                previous = last_put[handle]
                count = (put-previous) % channel['entries']
                if not count:
                    pending_writes.clear();continue
                entries = []
                for n in range(count):
                    entry = gpu_bytes(channel['fifo']+((previous+n)%channel['entries'])*8,8)
                    bits = struct.unpack('<Q',entry)[0]
                    address = bits & ((1<<40)-1) & ~3
                    words = (bits>>42) & ((1<<21)-1)
                    push = gpu_bytes(address, words*4)
                    entries.append(dict(entry=entry.hex(), address=address, bytes=push.hex()))
                launch = dict(seq=seq, record_offset=start, phase=phase, channel=handle, token=value,
                              previous=previous, put=put, entries=entries, writes=list(pending_writes))
                pending_writes.clear()
                copy_engine=any(r['parent']==handle and r['cls']==0xcab5 for r in resources)
                completion=completion_packet(entries,copy_engine)
                if completion is not None:
                    launch['completion']=dict(completion,before=gpu_bytes(completion['va'],16).hex())
                launch['gpu_completions']=[]
                launch['observed_completion_before']={str(address):gpu_bytes(address,8).hex() for address in observed_addresses} if phase.startswith('prompt-') else {}
                for e in entries:
                    for _,qmd,_ in decoder.find_qmd(bytes.fromhex(e['bytes']),any_geometry=True):
                        def bits(hi,lo):return (int.from_bytes(qmd,'little')>>lo)&((1<<(hi-lo+1))-1)
                        address=bits(511,480)|(bits(536,512)<<32)
                        if bits(288,288) and address:
                            launch['gpu_completions'].append(dict(va=address,value=bits(607,544),before=gpu_bytes(address,8).hex()))
                configuration=False;work=False
                bindings=bound.setdefault(handle,{})
                for e in entries:
                    for subchannel,method,value in method_packets(bytes.fromhex(e['bytes'])):
                        if method==0:bindings[subchannel]=value
                        if bindings.get(subchannel)==0xcec0:
                            if method in (0x2a0,0x2a4,0x2e4,0x2e8,0x2ec,0x790,0x794,0x7b0,0x7b4,0x25f8,0x25fc):configuration=True
                            if method in (0x2b4,0x2c0,0x318):work=True
                if phase=='setup' and configuration:
                    (mixed_setup if work else setup_updates).append(launch)
                if handle not in first:first[handle] = launch
                if phase != 'setup':streams.append(launch)
                last_put[handle] = put
            elif kind == 7:
                label = checkpoint_label(data,seq)
                if label.endswith(('-after','-sampled')):
                    phase = 'checkpoint'
            elif kind == 27:
                label = checkpoint_label(data,seq)
                pending_writes.clear()
                # Snapshot DMA uses auxiliary channels, so resync their recorded
                # queue cursors; a channel not yet observed keeps its old cursor.
                for handle, channel in channels.items():
                    if observed(channel['userd_memory'], channel['userd_offset'] + 0x8c, 4):
                        last_put[handle] = channel_put(channel)
                phase = label if label.endswith(('-before','-after')) else 'setup'
                if label.endswith('-sampled'):break
    # Inline QMD release payloads can be reduction operands, not the resulting
    # counter value. In particular the production sampler's four reductions
    # publish operand 1 while the observed counter changes from 6 to 10.
    # Qualify those releases across both actual checkpoint pairs as well.
    from importlib.util import module_from_spec,spec_from_file_location
    spec=spec_from_file_location('completion_state',Path(__file__).with_name('image-state.py'))
    state_reader=module_from_spec(spec);spec.loader.exec_module(state_reader)
    if image.get('rooted_graph_completions'):
        contracts=rooted_completions(image,streams,contracts,state_reader,decoder)
    known={(c['phase'],c['va'])for contract in contracts for c in contract['observations']}
    for phase in dict.fromkeys(s['phase']for s in streams if s['phase'].startswith('prompt-')):
        releases={g['va']for s in streams if s['phase']==phase for g in s['gpu_completions']}
        for address in sorted(releases):
            if(phase,address)in known:continue
            suffix='-g'+phase.split('-g',1)[1]
            observations=[]
            for before in image['checkpoints']:
                if not before['label'].endswith(suffix):continue
                label=before['label']
                end=label[:-6]+'after'if label.endswith('-before')else label.split('-g',1)[0]+'-sampled'
                after=next(s for s in image['checkpoints']if s['label']==end)
                initial=state_reader.gpu_bytes(image,before,address,8)
                final=state_reader.gpu_bytes(image,after,address,8,host_entry=True)
                old,new=struct.unpack('<Q',initial)[0],struct.unpack('<Q',final)[0]
                assert old<2**32 and new<2**32,('Unqualified inline QMD release',phase,hex(address),old,new)
                observations.append(dict(phase=label,va=address,before=initial.hex(),value=new))
            assert len(observations)==2,('Need paired inline completion observations',phase,hex(address))
            contracts.append(dict(source='inline QMD with observed checkpoint endpoints',observations=observations))
            known.update((c['phase'],c['va'])for c in observations)
    counter_resets=[]
    for contract in contracts:
        for c in contract['observations']:
            matching=[s for s in streams if s['phase']==c['phase']]
            if not matching:continue
            initial=matching[0]['observed_completion_before'].get(str(c['va']),c['before'])
            # An inline producer must finish before a later copy-engine
            # publication can replay its CPU-written dependency state. Waiting
            # only after that copy can return the preceding sampler's output.
            producers=[s for s in matching if any(g['va']==c['va']for g in s['gpu_completions'])]
            target=producers[-1]if contract.get('source')=='inline QMD with observed checkpoint endpoints'and producers else matching[-1]
            # A retained inline descriptor need not execute in this phase.
            # Its unchanged observed field cannot certify progress, and its
            # reduction operand must never remain as an expected final value.
            for launch in matching:
                launch['gpu_completions']=[g for g in launch['gpu_completions'] if g['va']!=c['va']]
            if struct.unpack('<Q',bytes.fromhex(initial))[0]==c['value']:continue
            # A graph-wide counter can be written by several publications.
            # Initialize it once at the program boundary; never reset completed
            # work when a later submission merely observes its final value.
            if not any(r['va']==c['va']for r in counter_resets):counter_resets.append(dict(va=c['va'],before=initial))
            target['gpu_completions'].append(dict(va=c['va'],before=initial,value=c['value'],reset=False))
    print('IMAGE_GRAPH_COMPLETIONS',len(contracts),flush=True)
    output = dict(format='modelos-submissions-v1', publication='GP_PUT' if publication_mode else 'doorbell',source=image['raw'],graph_completions=contracts,counter_resets=counter_resets, resources=resources, controls=controls,
                  channels=list(channels.values()), tokens=tokens, setup=list(first.values()), setup_updates=setup_updates,mixed_setup=mixed_setup,launches=streams)
    (run/'streams.json').write_text(json.dumps(output,indent=2)+'\n')
    used={s['channel'] for s in streams}
    print('IMAGE_SETUP_UPDATES',[(s['seq'],s['channel']) for s in setup_updates if s['channel'] in used],'mixed',[(s['seq'],s['channel']) for s in mixed_setup if s['channel'] in used],flush=True)
    print('IMAGE_STREAMS',len(channels),'channels',len(streams),'launches',sum(len(x['entries']) for x in streams),'GPFIFO entries',flush=True)
    return output
