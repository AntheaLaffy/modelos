"""Recover source Program publications from retained page and store records.

Preserve command bytes and journal offsets; exclude model-owned bytes from
replay writes. The result is a producer input, not GPU execution or a model
snapshot. Channel/context maintenance follows the source publication order.
"""
import argparse
from array import array
import bisect
import importlib.util
import json
from pathlib import Path
import struct
import sys

# The recording modules this loads import `kernels.capture.recording`, so the
# repository root is on the path before they run; without it the script worked
# only when its caller had already put it there.
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

MISSING = (1 << 64) - 1
FILE_REFERENCE = 1 << 63


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def owned_spans(image):
    spans = [(v['cpu'], v['cpu'] + v['bytes']) for v in image['host_roles']]
    views = list(image['cpu_mappings'].values())
    for checkpoint in image['checkpoints']:
        for obj in image['model_memory'].get(checkpoint['label'], []):
            start, end = obj['address'], obj['address'] + obj['bytes']
            if obj['host']:
                spans.append((start, end))
                continue
            for mapping in checkpoint['gpu_mappings']:
                lo, hi = max(start, mapping['va']), min(end, mapping['va'] + mapping['bytes'])
                if lo >= hi:
                    continue
                offset = mapping['offset'] + lo - mapping['va']
                for view in views:
                    if view.get('memory') == mapping['memory'] and offset + hi - lo <= view['bytes']:
                        spans.append((view['cpu'] + offset, view['cpu'] + offset + hi - lo))
    merged = []
    for lo, hi in sorted(spans):
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(hi, merged[-1][1]))
        else:
            merged.append((lo, hi))
    return merged


def prepare(state, output, *, post_prefill=False):
    image = json.loads(Path(state).read_text())
    root = Path(__file__).resolve().parents[3]
    records = module('program_pages', root / 'kernels/capture/recording/image-state.py').records
    from kernels.capture.recording import decode as decoder
    packets = module('program_packets', root / 'kernels/capture/recording/image-stream.py')
    views = {int(k): v for k, v in image['cpu_mappings'].items()}
    spans = owned_spans(image)
    span_starts = [a for a, b in spans]

    def unowned(start, count):
        end = start + count
        at = max(0, bisect.bisect_right(span_starts, start) - 1)
        for lo, hi in spans[at:]:
            if hi <= start:
                continue
            if lo >= end:
                break
            if start < lo:
                yield start, min(lo, end) - start
            start = max(start, hi)
            if start >= end:
                return
        if start < end:
            yield start, end - start

    transactions = []
    checkpoints = {c['label']: c for c in image['checkpoints']}
    for kind, boundaries in (('window', image['windows']), ('mtp', image['mtp_transactions']),
                             ('prefill', image.get('prefill_transactions', []))):
        for before, after in zip(boundaries[::2], boundaries[1::2]):
            # A prefill record carries the chunk's rows in info[1]; a window's in info[1] too, an MTP
            # transaction's in info[2]. All three name the pair of checkpoints that bound the span.
            prefix = kind if kind != 'mtp' else 'mtp-draft' if before['info'][1] else 'mtp-prefill'
            rows = before['info'][2 if kind == 'mtp' else 1]
            transactions.append(dict(name='%s-%d-%d' % (prefix, rows, before['seq']),
                kind=prefix, rows=rows, protocol=before['info'],
                before=before['checkpoint'], after=after['checkpoint'],
                begin_seq=checkpoints[before['checkpoint']]['seq'],
                end_seq=checkpoints[after['checkpoint']]['seq'], launches=[]))
    transactions.sort(key=lambda row: row['begin_seq'])
    if post_prefill:
        # Prefill::run marks its after-boundary before on_chunk calls E-9.
        # Recover that retained interval separately; it can also contain
        # callback/checkpoint work, so do not label every command draft K/V.
        transactions = [dict(name='post-prefill-%d-%d' % (left['rows'], left['end_seq']),
            kind='post-prefill', rows=left['rows'], protocol=left['protocol'],
            before=left['after'], after=right['before'], begin_seq=left['end_seq'],
            end_seq=right['begin_seq'], launches=[])
            for left, right in zip(transactions, transactions[1:])
            if left['kind'] == 'prefill' and left['end_seq'] < right['begin_seq']]
    pages, calls, channels, tokens, puts, bindings, mappings = {}, {}, {}, {}, {}, {}, {}
    pending, maintenance = [], []
    auxiliary = False
    active = None
    checkpoint_start = False
    raw_path = Path(image['raw'])
    with raw_path.open('rb') as raw:
        def memory_bytes(memory, offset, count):
            candidates = [k for k, v in views.items() if v.get('memory') == memory
                          and offset + count <= v['bytes'] and k in pages]
            for identity in candidates:
                result = bytearray()
                cursor = offset
                while len(result) < count:
                    page, within = divmod(cursor, 4096)
                    reference = pages[identity][page]
                    if reference == MISSING or reference & FILE_REFERENCE:
                        break
                    n = min(count - len(result), 4096 - within)
                    if reference:
                        raw.seek(reference + within)
                        data = raw.read(n)
                        if len(data) != n:
                            raise ValueError('Truncated command page')
                    else:
                        data = bytes(n)
                    result.extend(data)
                    cursor += n
                if len(result) == count:
                    return bytes(result)
            raise ValueError('Command span absent from recorded pages: memory=%d offset=%d bytes=%d' % (memory, offset, count))

        def gpu_bytes(address, count):
            mapping = next((v for v in mappings.values() if v['va'] <= address
                            and address + count <= v['va'] + v['bytes']), None)
            if mapping is None:
                raise ValueError('Command VA has no live source mapping: %x' % address)
            return memory_bytes(mapping['memory'], mapping['offset'] + address - mapping['va'], count)

        for record in records(raw_path):
            kind, data, seq = record['kind'], record['data'], record['seq']
            a, b, c = record['a'], record['b'], record['c']
            if kind in (5, 34) and not record['result']:
                pages[c] = array('Q', [MISSING]) * ((b + 4095) // 4096)
            elif kind == 6:
                pages.pop(c, None)
            elif kind == 36:
                pages.pop(a, None)
            elif kind in (8, 19, 23, 47, 48):
                pages[b][c // 4096] = (0 if kind == 19 else
                    FILE_REFERENCE | record['payload'] if kind in (47, 48) else record['payload'])
                # Anonymous CPU observations have no GPU backing to replay.
                if kind == 23 and not auxiliary and views[b].get('memory') is not None:
                    lo = views[b]['cpu'] + c
                    for address, n in unowned(lo, len(data)):
                        pending.append(dict(memory=views[b]['memory'], offset=c + address - lo,
                            source=record['payload'] + address - lo, bytes=n))
            elif kind == 20:
                va, size, offset, client, memory, source, _ = struct.unpack('<QQQIIII', data)
                mappings[(client, va)] = dict(va=va, bytes=size, offset=offset, memory=memory, client=client)
            elif kind == 25:
                mappings = {key: v for key, v in mappings.items() if (v['client'], v['memory']) != (a, b)}
            elif kind == 30:
                end = a + b
                if b:
                    updated = {}
                    for key, mapping in mappings.items():
                        lo, hi = mapping['va'], mapping['va'] + mapping['bytes']
                        if hi <= a or lo >= end:
                            updated[key] = mapping
                        else:
                            if lo < a:
                                updated[key] = dict(mapping, bytes=a-lo)
                            if hi > end:
                                updated[(mapping['client'], end)] = dict(mapping, va=end,
                                    bytes=hi-end, offset=mapping['offset']+end-lo)
                    mappings = updated
            elif kind == 1:
                calls[seq] = dict(command=b & 255, input={}, output={})
            elif kind in (11, 12):
                calls[seq]['input' if kind == 11 else 'output'][c] = data
            elif kind == 2:
                call = calls.pop(seq, None)
                if not call or record['result']:
                    continue
                top = call['output'].get(0, b'')
                if call['command'] == 0x2b and len(top) == 48 and not struct.unpack_from('<I', top, 40)[0]:
                    client, parent, handle, cls = struct.unpack_from('<4I', top)
                    params = call['input'].get(1, b'')
                    if cls == 0xc96f:
                        channels[handle] = dict(handle=handle, parent=parent,
                            context_share=struct.unpack_from('<I', params, 24)[0],
                            fifo=struct.unpack_from('<Q', params, 8)[0],
                            entries=struct.unpack_from('<I', params, 16)[0],
                            userd_memory=struct.unpack_from('<I', params, 36)[0],
                            userd_offset=struct.unpack_from('<Q', params, 72)[0])
                        puts[handle] = 0
                elif call['command'] == 0x2a and len(top) == 32 and not struct.unpack_from('<I', top, 28)[0]:
                    client, obj, command = struct.unpack_from('<3I', top)
                    value = call['output'].get(3, b'')
                    if command == 0xc36f0108 and len(value) == 4:
                        tokens[obj] = struct.unpack('<I', value)[0]
            elif kind == 39:
                auxiliary = bool(a)
            elif kind == 14:
                # The recorder's auxiliary bracket is thread-local, so a doorbell the engine's host thread
                # writes inside the observer's DMA window arrives with the auxiliary flag set; the channel
                # identity is the whole test. The store record's own sequence names its transaction, because
                # pages flushed before a checkpoint's record still belong to the span that record opens.
                offset = a - views[b]['cpu']
                channel = next((v for v in channels.values() if v['userd_memory'] == views[b].get('memory')
                                and v['userd_offset'] + 0x8c == offset), None)
                if channel is None:
                    continue
                width, put = decoder.store_value(data)
                handle = channel['handle']
                previous = puts[handle]
                count = (put - previous) % channel['entries']
                if count > channel['entries'] // 2:   # the ring wrapped past its baseline in one step
                    previous, count = put, 0
                puts[handle] = put
                if not count:
                    pending.clear()
                    continue
                entries = []
                for n in range(count):
                    entry = gpu_bytes(channel['fifo'] + ((previous+n) % channel['entries']) * 8, 8)
                    bits = struct.unpack('<Q', entry)[0]
                    address, words = bits & ((1 << 40)-1) & ~3, (bits >> 42) & ((1 << 21)-1)
                    # A slot the engine had not yet filled when the page was captured stays zero; keep the
                    # submission's address with no command bytes rather than failing the whole transaction.
                    entries.append(dict(entry=entry.hex(), address=address,
                                        bytes=gpu_bytes(address, words*4).hex() if address else ''))
                launch = dict(seq=seq, channel=handle, token=tokens.get(handle), previous=previous,
                              put=put, entries=entries, writes=list(pending))
                pending.clear()
                completion = packets.completion_packet(entries)
                if completion is not None:
                    launch['completion'] = dict(completion, before=gpu_bytes(completion['va'], 16).hex())
                bound = bindings.setdefault(handle, {})
                configuration = work = False
                for entry in entries:
                    for sub, method, value in packets.method_packets(bytes.fromhex(entry['bytes'])):
                        if method == 0:
                            bound[sub] = value
                        if bound.get(sub) == 0xcec0:
                            configuration |= method in (0x2a0, 0x2a4, 0x2e4, 0x2e8, 0x2ec, 0x790, 0x794, 0x7b0, 0x7b4, 0x25f8, 0x25fc)
                            work |= method in (0x2b4, 0x2c0, 0x318)
                launch.update(configuration=configuration, work=work)
                owner = next((v for v in transactions if v['begin_seq'] <= seq <= v['end_seq']), None)
                if owner is not None and not (checkpoint_start and not configuration):
                    owner['launches'].append(launch)
                elif configuration:
                    maintenance.append(launch)
            elif kind == 7:
                checkpoint_start = True
            elif kind == 27:
                for handle, channel in channels.items():
                    puts[handle] = struct.unpack('<I', memory_bytes(channel['userd_memory'], channel['userd_offset']+0x8c, 4))[0]
                pending.clear()
                active = next((v for v in transactions if v['begin_seq'] == seq), None)
                if active is not None:
                    active['maintenance'] = list(maintenance)
                checkpoint_start = False

    for transaction in transactions:
        used = {v['channel'] for v in transaction['launches']}
        shares = {channels[h]['context_share'] for h in used if channels[h]['context_share']}
        transaction['setups'] = [s for s in transaction.pop('maintenance')
            if s['channel'] in used or channels[s['channel']]['context_share'] in shares]
        used.update(s['channel'] for s in transaction['setups'])
        transaction['channels'] = [channels[h] for h in sorted(used)]
    result = dict(format='modelos-source-program-streams-v1', source_state=str(Path(state).resolve()),
        raw=str(raw_path), transactions=transactions, excluded_host_spans=spans,
        boundary='Original source commands, publication order and nonmodel journal references; '
                 'no copied model bank, new GPU execution or serving result')
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result) + '\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--post-prefill', action='store_true',
                        help='read on_chunk intervals after prefill, before the next model transaction')
    args = parser.parse_args()
    result = prepare(args.state, args.output, post_prefill=args.post_prefill)
    print(json.dumps(dict(transactions=[dict(name=t['name'], publications=len(t['launches']),
        entries=sum(len(v['entries']) for v in t['launches']), setups=len(t['setups']))
        for t in result['transactions']], boundary=result['boundary'])))


if __name__ == '__main__':
    main()
