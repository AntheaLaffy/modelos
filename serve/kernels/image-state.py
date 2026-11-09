"""Compile recorded bytes into a same-VA image; leave GPU programs opaque."""
from array import array
from collections import Counter
import json
from pathlib import Path
import struct

MISSING = (1 << 64) - 1


def gpu_bytes(image, state, address, count, host_entry=False):
    """Read a named slot from captured bytes, with no CUDA or kernel knowledge."""
    mapping = next((m for m in state['gpu_mappings'] if m['va']<=address and address+count<=m['va']+m['bytes']), None)
    views = {int(k): v for k, v in image['cpu_mappings'].items()}
    observed = state.get('host_entry', state['coverage']) if host_entry else state['coverage']
    coverage = {c['mapping']: c for c in observed}
    if mapping:
        offset = mapping['offset'] + address-mapping['va']
        candidates = [identity for identity, view in views.items() if view.get('memory')==mapping['memory'] and view['bytes']>=offset+count and identity in coverage]
        assert candidates, ('GPU slot has no recorded CPU view', hex(address))
        identity = candidates[-1]
    else:
        pool = next(p for p in state['semaphore_pools'] if p['va']<=address and address+count<=p['va']+p['bytes'])
        identity, offset = pool['mapping'], address-pool['va']
    result = bytearray()
    with Path(coverage[identity]['index']).open('rb') as index, Path(image['raw']).open('rb') as raw:
        while len(result)<count:
            page, within = divmod(offset,4096)
            index.seek(page*8)
            position = struct.unpack('<Q', index.read(8))[0]
            assert position != MISSING
            size = min(count-len(result),4096-within)
            if position:
                raw.seek(position+within);result.extend(raw.read(size))
            else:
                result.extend(bytes(size))
            offset += size
    return bytes(result)


def records(path):
    with path.open('rb') as stream:
        while data := stream.read(56):
            assert len(data) == 56
            magic, kind, seq, a, b, c, result, error, size = struct.unpack('<IIQQQQqII', data)
            assert magic == 0x31544c4d
            position = stream.tell()
            payload = stream.read(size)
            assert len(payload) == size
            yield dict(kind=kind, seq=seq, a=a, b=b, c=c, result=result, error=error,
                       data=payload, payload=position)


def restore_observer_tags(image):
    """Upgrade cached metadata from the recording without rewriting page indices."""
    groups=[image['imports']]+[s['imports']for s in image['checkpoints']]
    if all('observer_owned'in item for group in groups for item in group):return
    imports={};auxiliary=0
    with Path(image['raw']).open('rb')as stream:
        while header:=stream.read(56):
            assert len(header)==56
            magic,kind,seq,a,b,c,result,error,size=struct.unpack('<IIQQQQqII',header)
            assert magic==0x31544c4d
            if kind==39:auxiliary=a
            elif kind==35:imports[(a,c,result)]=auxiliary==1
            stream.seek(size,1)
    for group in groups:
        for item in group:
            item['observer_owned']=imports[(item['client'],item['memory'],item['mapping'])]


def compile_state(run, metadata_only=False, *, raw=None, record_source=None):
    from importlib.util import module_from_spec, spec_from_file_location
    # Reuse the existing instruction decoder only for the recorded CPU store.
    if not metadata_only:
        spec = spec_from_file_location('normalizer', Path(__file__).resolve().parents[1] / 'gpu-l1/normalize.py')
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
    if raw is None:
        slot_files = sorted(run.glob('slots-*-prompt-a-*.json'))
        pid = (slot_files[0].name.split('-')[1] if slot_files else
               max(run.glob('events-*.bin'), key=lambda p: p.stat().st_size).stem.split('-')[1])
        raw = run / ('events-' + pid + '.bin')
    else:
        raw = Path(raw)
        pid = raw.stem.split('-')[-1]
    source = records if record_source is None else record_source
    maps, allocations, gpu_maps, snapshots, stores, gaps = {}, {}, {}, [], [], Counter()
    indices = {}
    host_entry = {}
    reservations = {}
    imports, semaphore_pools = {}, {}
    active = None
    auxiliary = 0
    publications, userds = [], {}
    for r in source(raw):
        kind, data = r['kind'], r['data']
        if kind in (5, 34) and r['result'] == 0:
            maps[r['c']] = dict(cpu=r['a'], bytes=r['b'], prot=struct.unpack_from('<I', data)[0], source='mmap' if kind==5 else 'registered CPU view')
            indices[r['c']] = None if metadata_only else array('Q', [MISSING]) * ((r['b'] + 4095)//4096)
        elif kind == 6:
            indices.pop(r['c'], None)
        elif kind == 36:
            indices.pop(r['a'], None)
        elif kind in (8, 23, 19):
            if metadata_only:
                assert kind==23, 'A live-metadata recording must not contain GPU snapshots'
                continue
            assert r['b'] in indices
            indices[r['b']][r['c']//4096] = 0 if kind == 19 else r['payload']
        elif kind == 43 and not metadata_only:
            identity=r['b']
            if identity not in host_entry:
                host_entry[identity]=array('Q',[MISSING])*((maps[identity]['bytes']+4095)//4096)
            host_entry[identity][r['c']//4096]=r['payload']
        elif kind == 20:
            va, size, offset, client, memory, source, _ = struct.unpack('<QQQIIII', data)
            gpu_maps[(client, va)] = dict(va=va, bytes=size, offset=offset, client=client, memory=memory, source=source)
        elif kind == 21:
            allocations[(r['a'], r['c'])] = dict(client=r['a'], device=r['b'], memory=r['c'], cls=r['result'], params=data.hex())
        elif kind == 25:
            allocations.pop((r['a'], r['b']), None)
            imports.pop((r['a'], r['b']), None)
            gpu_maps = {key: m for key, m in gpu_maps.items() if (m['client'], m['memory']) != (r['a'], r['b'])}
        elif kind == 31:
            reservations[r['a']] = r['b']
        elif kind == 33:
            semaphore_pools[r['a']] = dict(va=r['a'], bytes=r['b'], mapping=r['c'], params=data.hex())
        elif kind == 35:
            imports[(r['a'], r['c'])] = dict(client=r['a'], device=r['b'], memory=r['c'], mapping=r['result'], params=data.hex(),observer_owned=auxiliary==1)
            maps[r['result']]['memory'] = r['c']
        elif kind == 30:
            begin = r['a']
            length = r['b'] or reservations.pop(begin, 0) or max([m['bytes'] for m in gpu_maps.values() if m['va']==begin], default=0)
            assert length, ('Unknown UVM range', hex(begin))
            semaphore_pools.pop(begin, None)
            end = begin + length
            remaining = {}
            for key, mapping in gpu_maps.items():
                lo, hi = mapping['va'], mapping['va'] + mapping['bytes']
                if hi <= begin or lo >= end:
                    remaining[key] = mapping
                else:
                    if lo < begin:
                        remaining[key] = dict(mapping, bytes=begin-lo)
                    if hi > end:
                        remaining[(mapping['client'], end)] = dict(mapping, va=end, bytes=hi-end, offset=mapping['offset']+end-lo)
            gpu_maps = remaining
        elif kind in (22, 24):
            if kind == 22 and r['result']:
                gaps['cpu_map_status_%x' % r['result']] += 1
            elif kind == 22:
                maps[r['c']]['memory'] = r['a']
            elif r['b'] in maps:
                maps[r['b']]['memory'] = r['a']
        elif kind == 42:
            userds[(r['b'],r['a']+0x8c)] = r['c']
        elif kind == 14 and not metadata_only:
            offset=r['a']-maps[r['b']]['cpu']
            publication=userds.get((r['b'],r['a']))
            if not publication and not (maps[r['b']]['prot']==2 and offset==0x90):continue
            width, value = module.store_value(data)
            (publications if publication else stores).append(dict(seq=r['seq'], mapping=r['b'], offset=offset, width=width, value=value, auxiliary=auxiliary,channel=publication))
        elif kind == 39:
            auxiliary = r['a']
        elif kind == 9:
            gaps['observation_error_%d' % r['error']] += 1
        elif kind == 7:
            active = data.decode()
            host_entry = {}
        elif kind == 27:
            label = data.decode()
            if active == label and not metadata_only:
                directory = run / ('state-' + active)
                directory.mkdir(exist_ok=True)
                coverage = []
                for identity, index in indices.items():
                    if not maps[identity]['prot'] & 1:
                        continue
                    path = directory / ('pages-%d.bin' % identity)
                    with path.open('wb') as stream:
                        index.tofile(stream)
                    coverage.append(dict(mapping=identity, pages=len(index), missing=index.count(MISSING), zero=index.count(0), index=str(path)))
                entry_coverage=[]
                for identity,index in host_entry.items():
                    path=directory/('host-entry-pages-%d.bin'%identity)
                    with path.open('wb')as stream:index.tofile(stream)
                    entry_coverage.append(dict(mapping=identity,pages=len(index),missing=index.count(MISSING),zero=index.count(0),index=str(path)))
                snapshots.append(dict(label=active, seq=r['seq'], coverage=coverage,
                                      **(dict(host_entry=entry_coverage)if host_entry else {}),
                                      allocations=list(allocations.values()), gpu_mappings=list(gpu_maps.values()),
                                      imports=list(imports.values()), semaphore_pools=list(semaphore_pools.values())))
    result = dict(format='modelos-live-metadata-v1' if metadata_only else 'modelos-gpu-state-v1', raw=str(raw),
                  allocations=snapshots[0]['allocations'] if snapshots else [],
                  gpu_mappings=snapshots[0]['gpu_mappings'] if snapshots else [],
                  imports=snapshots[0]['imports'] if snapshots else [],
                  semaphore_pools=snapshots[0]['semaphore_pools'] if snapshots else [],
                  cpu_mappings=maps,final_cpu_mappings={str(k):maps[k]for k in indices},final_gpu_mappings=list(gpu_maps.values()),
                  checkpoints=snapshots, doorbells=stores,publications=publications,
                  gaps=dict(gaps), slots=[str(p) for p in sorted(run.glob('slots-*.json'))],
                  boundary='captured stock bytes; native restore and token/latency gate are separate')
    if not metadata_only and (run / 'reference.json').exists():
        result['sampled_output_gate'] = []
        for reference in json.loads((run / 'reference.json').read_text()):
            phase=reference['phase']
            output=json.loads((run/('output-%s-%s.json'%(pid,phase))).read_text())['output']
            state=next(s for s in snapshots if s['label']==phase+'-sampled')
            value=gpu_bytes(result,state,output['va'],output['bytes'])
            fmt={'torch.int64':'q','torch.int32':'i'}[output['dtype']]
            tokens=list(struct.unpack('<'+fmt*(len(value)//struct.calcsize(fmt)),value))
            names=json.loads(sorted(run.glob('slots-*-'+phase+'-*.json'))[0].read_text())
            modes={v['values'] for k,v in names.items() if k.endswith('.forward_mode') and v.get('dtype')=='enum'}
            rows=reference['output_ids']
            count=len(rows[0]) if isinstance(rows[0],list) else len(rows)
            index=0 if count==1 or modes.intersection({'EXTEND','PREFILL'}) else 1
            if reference['output_ids'] and isinstance(reference['output_ids'][0],list):
                spec=spec_from_file_location('engine_layout',Path(__file__).with_name('image-sglang.py'))
                adapter=module_from_spec(spec);spec.loader.exec_module(adapter)
                names=json.loads(sorted(run.glob('slots-*-'+phase+'-*.json'))[0].read_text())
                suffix='.forward_batch.input_ids' if 'capture.entry_method' in names else '.buffers.input_ids'
                source=next(v for k,v in names.items() if k.endswith(suffix))
                start=next(t for t in snapshots if t['label'].startswith(phase+'-') and t['label'].endswith('-before'))
                initial=list(struct.unpack('<'+'q'*len(tokens),gpu_bytes(result,start,source['va'],8*len(tokens))))
                order=adapter.batch_order(run,phase,reference,initial=initial,sampled=tokens)
                expected=[reference['output_ids'][i][index] for i in order]
            else:
                order=[0];expected=reference['output_ids'][index:index+len(tokens)]
            assert tokens==expected, (phase,tokens,expected)
            result['sampled_output_gate'].append(dict(phase=phase,tokens=tokens,order=order,reference_index=index,exact=True))
    (run / 'image.json').write_text(json.dumps(result, indent=2) + '\n')
    print('IMAGE_STATE', len(allocations), 'allocations', len(gpu_maps), 'GPU mappings', len(snapshots), 'checkpoints', dict(gaps), flush=True)
    return result
