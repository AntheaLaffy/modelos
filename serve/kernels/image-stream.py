"""Recover opaque GPFIFO submissions and resource bindings from an image recording."""
import json
from pathlib import Path
import struct


def compile_streams(run):
    image = json.loads((run / 'image.json').read_text())
    views = {int(k): v for k, v in image['cpu_mappings'].items()}
    state = image['checkpoints'][0]
    host_memory = {a['memory'] for a in state['allocations']
                   if a['cls'] == 0x3e or struct.unpack_from('<I', bytes.fromhex(a['params']), 4)[0] == 13}
    host_memory.update(a['memory'] for a in state['imports'])
    host_views = {i for i, v in views.items() if v.get('memory') in host_memory or (v['prot']&2 and 'memory' in v)}
    host_views.update(p['mapping'] for p in state['semaphore_pools'])
    pages, calls, channels, tokens, last_put = {}, {}, {}, {}, {}
    resources, controls, streams, first = [], [], [], {}
    pending_writes = []
    auxiliary, phase = False, 'setup'
    # Decode only the CPU's MMIO store, never GPU program/QMD/parameter bytes.
    import importlib.util, sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[1] / 'gpu-l1'))
    spec = importlib.util.spec_from_file_location('store_decoder', Path(__file__).resolve().parents[1] / 'gpu-l1/normalize.py')
    decoder = importlib.util.module_from_spec(spec);spec.loader.exec_module(decoder)

    def memory_bytes(memory, offset, count):
        candidates = [i for i, v in views.items() if v.get('memory') == memory and v['bytes'] >= offset+count and i in pages]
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
                pages.setdefault(b, {})[c//4096] = bytes(result) if kind == 19 else data
                if kind == 23 and not auxiliary:
                    pending_writes.append(dict(mapping=b, memory=views[b].get('memory'), offset=c,
                                               source=start+56, bytes=size))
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
            elif kind == 39:
                auxiliary = bool(a)
            elif kind == 14:
                width, value = decoder.store_value(data)
                if auxiliary: continue
                assert width == 4 and a-views[b]['cpu'] == 0x90, ('Unknown MMIO operation',seq,width,hex(a),hex(value))
                assert value in tokens, ('Unknown work token',seq,hex(value))
                handle = tokens[value];channel = channels[handle]
                put = channel_put(channel)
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
                if handle not in first:first[handle] = launch
                if phase != 'setup':streams.append(launch)
                last_put[handle] = put
            elif kind == 7:
                label = data.decode()
                if label.endswith(('-after','-sampled')):
                    phase = 'checkpoint'
            elif kind == 27:
                label = data.decode()
                pending_writes.clear()
                # Snapshot DMA uses auxiliary channels, so resync their recorded queue cursors.
                for handle, channel in channels.items():
                    try:last_put[handle] = channel_put(channel)
                    except AssertionError:pass
                phase = label if label.endswith(('-before','-after')) else 'setup'
                if label.endswith('-sampled'):break
    output = dict(format='modelos-submissions-v1', source=image['raw'], resources=resources, controls=controls,
                  channels=list(channels.values()), tokens=tokens, setup=list(first.values()), launches=streams)
    (run/'streams.json').write_text(json.dumps(output,indent=2)+'\n')
    print('IMAGE_STREAMS',len(channels),'channels',len(streams),'launches',sum(len(x['entries']) for x in streams),'GPFIFO entries',flush=True)
    return output