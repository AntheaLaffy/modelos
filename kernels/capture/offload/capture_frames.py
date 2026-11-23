"""Materialize source QMD/PB frames at their actual publication versions.

Read only named command/counter spans from the retained page indices. No bank
scan, model-byte shadow, imported output IDs or replacement GPU arithmetic.
"""
import argparse
from contextlib import ExitStack
import importlib.util
import itertools
import json
import os
from pathlib import Path
import struct
import sys

# The recording modules this loads import `kernels.capture.recording`, so the
# repository root is on the path before they run.
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

MISSING = (1 << 64) - 1
FILE_REFERENCE = 1 << 63


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


class Checkpoint:
    def __init__(self, image, label):
        self.state = next(v for v in image['checkpoints'] if v['label'] == label)
        self.views = {int(k): v for k, v in image['cpu_mappings'].items()}
        self.coverage = {v['mapping']: v for v in self.state['coverage']}
        self.stack = ExitStack()
        self.raw = self.stack.enter_context(Path(image['raw']).open('rb', buffering=0))
        self.indices = {}

    def gpu_binding(self, address, size):
        mapping = next((v for v in self.state['gpu_mappings'] if v['va'] <= address
            and address + size <= v['va'] + v['bytes']), None)
        if mapping is None:
            raise ValueError('Unbound source command VA: %x bytes=%d' % (address, size))
        return mapping['memory'], mapping['offset'] + address - mapping['va']

    def read(self, memory, offset, size):
        candidates = [k for k, v in self.views.items() if v.get('memory') == memory
            and k in self.coverage and offset >= 0 and offset + size <= v['bytes']]
        if not candidates:
            raise ValueError('Source command backing has no indexed CPU alias')
        return self.read_index(candidates[-1], offset, size)

    def read_index(self, identity, offset, size):
        if offset < 0 or size < 0 or offset + size > self.views[identity]['bytes']:
            raise ValueError('Command read exceeds its recorded CPU alias')
        if identity not in self.indices:
            self.indices[identity] = self.stack.enter_context(
                Path(self.coverage[identity]['index']).open('rb', buffering=0))
        index = self.indices[identity]
        output = bytearray()
        while len(output) < size:
            page, within = divmod(offset, 4096)
            entry = os.pread(index.fileno(), 8, page * 8)
            if len(entry) != 8:
                raise ValueError('Command page exceeds index extent')
            reference = struct.unpack('<Q', entry)[0]
            if reference == MISSING:
                raise ValueError('Command page was not captured')
            if reference & FILE_REFERENCE:
                raise ValueError('A command descriptor unexpectedly names a source-file page')
            count = min(size - len(output), 4096 - within)
            block = os.pread(self.raw.fileno(), count, reference + within) if reference else bytes(count)
            if len(block) != count:
                raise ValueError('Truncated command payload')
            output.extend(block)
            offset += count
        return bytes(output)

    def gpu(self, address, size):
        # The driver semaphore pool is an explicit same-VA pinned CPU view,
        # not an RM allocation with a memory handle.
        for pool in self.state['semaphore_pools']:
            if pool['va'] <= address and address + size <= pool['va'] + pool['bytes']:
                return self.read_index(pool['mapping'], address - pool['va'], size)
        return self.read(*self.gpu_binding(address, size), size)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.stack.close()


def input_views(transaction, image, pre):
    """Resolve observed MTP host ports/residual rows to source-owned views."""
    if not transaction['kind'].startswith('mtp-'):
        return None
    info = transaction['protocol']
    ports = {}
    for name, index in (('tokens', 8), ('steps', 9), ('positions', 10), ('row', 11),
                        ('drafts', 12), ('probabilities', 13), ('force', 14)):
        address = info[index]
        if not address:
            ports[name] = None
            continue
        role = max((r for r in image['host_roles'] if r['cpu'] == address
                    and r['seq'] <= pre.state['seq']), key=lambda r: r['seq'])
        candidates = [(v['memory'], address-v['cpu']) for k, v in pre.views.items()
            if 'memory' in v and k in pre.coverage and v['cpu'] <= address
            and address+role['bytes'] <= v['cpu']+v['bytes']]
        if not candidates:
            raise ValueError('Mapped source input has no owned backing: ' + name)
        memory, offset = candidates[-1]
        aliases = [m['va']+offset-m['offset'] for m in pre.state['gpu_mappings']
            if m['memory'] == memory and m['offset'] <= offset
            and offset+role['bytes'] <= m['offset']+m['bytes']]
        ports[name] = dict(memory=memory, offset=offset, bytes=role['bytes'],
                           source_cpu=address, gpu_aliases=aliases)
    residuals = {}
    stride = info[19]*info[20]*4
    for name, index in (('window', 15), ('input', 16), ('source', 17), ('prompt_source', 18)):
        address = info[index]
        if not address:
            residuals[name] = None
            continue
        count = (transaction['rows'] if name == 'prompt_source' else info[3])*stride
        memory, offset = pre.gpu_binding(address, count)
        residuals[name] = dict(memory=memory, offset=offset, bytes=count, source_va=address)
    return dict(max_rows=info[3], heads=info[7], context=info[22],
        max_drafts=info[21], residual_row_bytes=stride, ports=ports, residuals=residuals,
        coupled=info[23], forcing=info[24], min_probability_bits=info[25])


def context_binding(transaction, checkpoint, packets):
    """Retain the context geometry that owns this Program's source operands.

    Maintenance on every channel in the same context share participates.
    Only hardware binding registers are exported; PCAS work and scheduler
    reference counters must not be replayed as context initialization.
    Bindings name source extents, not a grant of those extents to an Instance.
    """
    fields = dict(local_size_hi=0x2e4, local_size_lo=0x2e8, local_count=0x2ec,
        qmd_version=0x288, spa_version=0x310, texture_version=0x7ac,
        valid_bytes=0x208, header_limit=0x157c, sampler_limit=0x1564)
    addresses = dict(local=(0x790, 0x794), valid=(0x200, 0x204),
        headers=(0x1574, 0x1578), samplers=(0x155c, 0x1560),
        local_window=(0x7b0, 0x7b4), shared_window=(0x2a0, 0x2a4))
    methods = set(fields.values()) | {v for pair in addresses.values() for v in pair}
    registers = {}
    for launch in sorted(transaction['setups'] + transaction['launches'], key=lambda v: v['seq']):
        for entry in launch['entries']:
            for sub, method, value in packets.method_packets(bytes.fromhex(entry['bytes'])):
                if sub == 1 and method in methods:
                    registers[method] = value
    # A missing binding has no inferred storage or earlier Image fallback.
    result = {name: registers[method] for name, method in fields.items()}
    pointers = {name: registers[hi] << 32 | registers[lo]
        for name, (hi, lo) in addresses.items()}
    bindings = {}
    for name in ('local', 'valid', 'headers', 'samplers'):
        address = pointers[name]
        mapping = next(v for v in checkpoint.state['gpu_mappings']
            if v['va'] <= address < v['va'] + v['bytes'])
        offset = address - mapping['va']
        bindings[name] = dict(va=address, memory=mapping['memory'],
            offset=mapping['offset'] + offset, bytes=mapping['bytes'] - offset)
    result.update(local_window=pointers['local_window'], shared_window=pointers['shared_window'],
        local_bytes=bindings['local']['bytes'], header_bytes=bindings['headers']['bytes'],
        sampler_bytes=bindings['samplers']['bytes'], source_bindings=bindings)
    return result


def recover(transaction, image, payload, packets, decoder, transfers=None):
    frames, writes, dma = [], {}, {}
    order = itertools.count()
    with Checkpoint(image, transaction['before']) as pre, Checkpoint(image, transaction['after']) as post:
        for launch in sorted(transaction['setups'] + transaction['launches'], key=lambda v: v['seq']):
            for write in launch['writes']:
                write = dict(write, order=next(order))
                for page in range(write['offset'] // 4096, (write['offset'] + write['bytes'] - 1) // 4096 + 1):
                    writes.setdefault((write['memory'], page), []).append(write)
            # NVCDC0's pitched inline DMA (0x180/184/188/18c/190,
            # LAUNCH_DMA=0x1b0, LOAD_INLINE_DATA=0x1b4). E-9 uploads CB0
            # prefixes/arguments in these packets, not in CPU page stores.
            # Decode packet framing through the existing method library.
            for entry in launch['entries']:
                for sub, method, value in packets.method_packets(bytes.fromhex(entry['bytes'])):
                    if sub != 1:
                        continue
                    state = dma.setdefault((launch['channel'], sub), {})
                    if method in (0x180, 0x184, 0x188, 0x18c, 0x190):
                        state[method] = value
                    elif method == 0x1b0:
                        state['data'] = bytearray()
                        state['active'] = (bool(value & 1) and all(k in state for k in (0x180,0x184,0x188,0x18c))
                                           and state[0x180] > 0 and state[0x184] > 0)
                    elif method == 0x1b4 and state.get('active'):
                        state['data'].extend(struct.pack('<I', value))
                        size = state[0x180] * state[0x184]
                        if size and len(state['data']) >= size:
                            base = state[0x188] << 32 | state[0x18c]
                            for row in range(state[0x184]):
                                address = base + row * state.get(0x190, state[0x180])
                                block = bytes(state['data'][row*state[0x180]:(row+1)*state[0x180]])
                                update = dict(offset=address, bytes=len(block), data=block, order=next(order))
                                for page in range(address//4096, (address+len(block)-1)//4096+1):
                                    writes.setdefault(('gpu', page), []).append(update)
                            state['active'] = False
            if launch in transaction['setups']:
                continue

            def publication_bytes(address, size, provenance=None):
                # A chunk whose Program the engine builds inside the span has its QMD slots, and their
                # mapping, only at the after-checkpoint; everywhere else the before-state is the source.
                try:
                    memory, offset = pre.gpu_binding(address, size)
                    data = pre.read(memory, offset, size)
                    baseline = transaction['before']
                except ValueError:
                    memory, offset = post.gpu_binding(address, size)
                    data = post.read(memory, offset, size)
                    baseline = transaction['after']
                data = bytearray(data)
                changed = {}
                for page in range(offset // 4096, (offset + size - 1) // 4096 + 1):
                    for write in writes.get((memory, page), []):
                        changed[write['order']] = write
                for page in range(address//4096, (address+size-1)//4096+1):
                    for write in writes.get(('gpu', page), []):
                        changed[write['order']] = write
                applied = []
                for write in sorted(changed.values(), key=lambda v: v['order']):
                    base = address if 'data' in write else offset
                    lo, hi = max(base, write['offset']), min(base + size, write['offset'] + write['bytes'])
                    if lo < hi:
                        applied.append(write)
                        if 'data' in write:
                            block = write['data'][lo-write['offset']:hi-write['offset']]
                        else:
                            at = write['source'] + lo - write['offset']
                            block = os.pread(pre.raw.fileno(), hi-lo, at)
                        if len(block) != hi-lo:
                            raise ValueError('Truncated publication journal')
                        data[lo-base:hi-base] = block
                if not any(data) and not applied:
                    memory, offset = post.gpu_binding(address, size)
                    data = post.read(memory, offset, size)
                    baseline = transaction['after']
                if provenance is not None:
                    provenance.update(checkpoint=baseline, journal_writes=sum('source' in v for v in applied),
                                      inline_writes=sum('data' in v for v in applied))
                return bytes(data)

            todo, inline, seen, counters, programs, constants = [], {}, {}, {}, set(), set()
            transfer = (transfers or {}).get(launch['seq'])
            for entry in (() if transfer is not None else launch['entries']):
                data = bytes.fromhex(entry['bytes'])
                todo.extend((value << 8, None) for sub, method, value in packets.method_packets(data) if method == 0x2b4)
                for at, qmd, address in decoder.find_qmd(data, any_geometry=True):
                    inline[address] = qmd
                    todo.append((address, qmd))
            while todo:
                address, qmd = todo.pop()
                if address in seen:
                    continue
                if qmd is None:
                    qmd = inline[address] if address in inline else publication_bytes(address, 384)
                value = int.from_bytes(qmd, 'little')
                bits = lambda hi, lo: value >> lo & ((1 << (hi-lo+1))-1)
                if bits(471, 468) != 5:
                    raise ValueError('Publication seq=%d names non-QMDv5 bytes at%x' % (launch['seq'], address))
                seen[address] = qmd
                program = (bits(1055, 1024) | bits(1076, 1056) << 32) << 4
                if program:
                    programs.add(program)
                for cb in range(8):
                    if bits(1856+cb*4, 1856+cb*4):
                        va = (bits(1375+cb*64, 1344+cb*64) | bits(1394+cb*64, 1376+cb*64) << 32) << 6
                        constants.add((cb, va, bits(1407+cb*64, 1395+cb*64) << 4))
                for n, low in enumerate((480, 768, 896)):
                    if bits(288+n*16, 288+n*16):
                        target = bits(low+31, low) | bits(low+56, low+32) << 32
                        width = 8 if bits(300+n*16, 300+n*16) else 4
                        before, after = pre.gpu(target, width), post.gpu(target, width)
                        counters[target] = dict(va=target, width=width,
                            before=int.from_bytes(before, 'little'), value=int.from_bytes(after, 'little'),
                            changed=before != after)
                for n in (0, 1):
                    if bits(336+n*8, 336+n*8):
                        todo.append((bits(415+n*32, 384+n*32) << 8, None))
            constant_rows = []
            for cb, va, size in sorted(constants):
                row = dict(slot=cb, va=va, bytes=size)
                if cb == 0 and size:
                    # Dynamic E-9 launches reuse driver parameter storage.
                    # Apply the same publication journal as the descriptor;
                    # a capture-final bank is not that launch's arguments.
                    try:
                        provenance = {}
                        block = publication_bytes(va, size, provenance)
                    except ValueError as error:
                        row['snapshot_error'] = str(error)
                    else:
                        payload.write(bytes((-payload.tell()) % 8))
                        row['snapshot'] = dict(source_offset=payload.tell(), bytes=len(block), **provenance)
                        payload.write(block)
                constant_rows.append(row)
            payload.write(bytes((-payload.tell()) % 8))
            qmd_offset = payload.tell()
            for address, qmd in sorted(seen.items()):
                payload.write(struct.pack('<Q', address))
                payload.write(qmd)
            pushes = []
            for entry in launch['entries']:
                data = bytes.fromhex(entry['bytes'])
                offset = payload.tell()
                payload.write(data)
                pushes.append(dict(source_offset=offset, bytes=len(data)))
            frames.append(dict(seq=launch['seq'], channel=launch['channel'], work=launch['work'],
                qmd_offset=qmd_offset, qmd_stride=392, qmds=len(seen), push=pushes,
                completion=launch.get('completion'), counter_observations=list(counters.values()),
                counter_scope='transaction before/after checkpoints',
                program_references=sorted(programs),
                constant_buffers=constant_rows))
            if transfer is not None:
                frames[-1]['caller_transfer'] = transfer
    return dict(name=transaction['name'], kind=transaction['kind'], rows=transaction['rows'],
        protocol=transaction['protocol'], before=transaction['before'], after=transaction['after'],
        publications=frames, inputs=input_views(transaction, image, pre),
        context=context_binding(transaction, pre, packets))


def prepare(streams, output, transfers=None):
    streams = Path(streams)
    source = json.loads(streams.read_text())
    image = json.loads(Path(source['source_state']).read_text())
    root = Path(__file__).resolve().parents[3]
    packets = module('frame_packets', root / 'kernels/capture/recording/image-stream.py')
    from kernels.capture.recording import decode as decoder
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'frames.bin').open('wb') as payload:
        by_seq = {row['publication']: row for row in transfers or []}
        transactions = [recover(t, image, payload, packets, decoder, by_seq) for t in source['transactions']]
    result = dict(format='modelos-source-program-frames-v1', source_streams=str(streams.resolve()),
        source_state=source['source_state'], raw=source['raw'], payload='frames.bin',
        payload_bytes=(output / 'frames.bin').stat().st_size, transactions=transactions,
        boundary='Publication-versioned original QMD/PB bytes and observed counter transitions; '
                 'no model-bank restore, GPU replay, draft acceptance or serving result')
    (output / 'image.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--streams', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--transfers', type=Path,
                        help='Explicit caller-owned input transfers; original publications remain external evidence')
    args = parser.parse_args()
    result = prepare(args.streams, args.output,
                     json.loads(args.transfers.read_text()) if args.transfers else None)
    print(json.dumps(dict(bytes=result['payload_bytes'], transactions=[dict(name=t['name'],
        publications=len(t['publications']), qmds=sum(p['qmds'] for p in t['publications']))
        for t in result['transactions']], boundary=result['boundary'])))


if __name__ == '__main__':
    main()
