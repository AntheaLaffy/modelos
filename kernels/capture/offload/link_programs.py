"""Link publication-versioned recordings into an Instance-relocatable Program.

QMD addresses in this artifact are Program-local relocation keys. Each source
publication receives its own keys even when the recording reused GPU storage.
Only typed QMD links and command references change; the offline typed linker
preserves code, data operands, counter addresses and native completion tails.
"""
import argparse
import json
from pathlib import Path
import struct


DESCRIPTOR = struct.Struct('<Q96I')


def relocate(raw, base):
    """Rebind QMDv5 control links; all kernel/data/counter operands stay opaque."""
    if not raw or len(raw) % DESCRIPTOR.size or not 0 < base < 1 << 40 or base & 255:
        raise ValueError('Invalid QMD source extent or target alignment')
    rows = [DESCRIPTOR.unpack_from(raw, at) for at in range(0, len(raw), DESCRIPTOR.size)]
    addresses = [row[0] for row in rows]
    if any(not a or a & 255 for a in addresses) or addresses != sorted(set(addresses)):
        raise ValueError('Original QMD addresses must be aligned, ordered and unique')
    if len(rows) > ((1 << 40)-base)//512:
        raise ValueError('Linked QMD bank exceeds the hardware address field')
    targets = {a: base+i*512 for i,a in enumerate(addresses)}
    images = []
    for row in rows:
        words = list(row[1:])
        if (words[14] >> 20) & 15 != 5:
            raise ValueError('Unsupported original QMD version')
        for k in range(2):
            if words[10] & (1 << (16+k*8)):
                address = words[12+k] << 8
                if address not in targets:
                    raise ValueError('QMD control link is outside its publication')
                words[12+k] = targets[address] >> 8
        images.append(struct.pack('<96I', *words))
    return rows, targets, images


def relocate_commands(original, rows, targets, images):
    """Patch only typed PCAS and complete inline-QMD packets."""
    if not original or len(original) % 4:
        raise ValueError('Invalid original command extent')
    data = bytearray(original)
    originals = {row[0]: struct.pack('<96I', *row[1:]) for row in rows}
    rebound = {row[0]: image for row,image in zip(rows,images)}
    def read(at): return struct.unpack_from('<I', original, at)[0]
    def put(at, value): struct.pack_into('<I', data, at, value)
    at = 0
    while at < len(original):
        header = read(at)
        opcode,sub,method,count = header >> 29, (header >> 13)&7, (header&0x1fff)*4, (header>>16)&0x1fff
        if not header:
            at += 4
            continue
        if opcode == 4:
            if sub == 1 and method == 0x2b4:
                address = count << 8
                if address not in targets or targets[address] >> 8 > 0x1fff:
                    raise ValueError('Immediate PCAS reference cannot be represented')
                put(at, (header & ~(0x1fff << 16)) | ((targets[address] >> 8) << 16))
            if sub == 1 and 0x318 <= method <= 0x49c:
                raise ValueError('Partial inline QMD update is not a complete descriptor')
            at += 4
            continue
        if opcode not in (1,3,5) or not count or count > (len(original)-at-4)//4:
            raise ValueError('Truncated or unsupported original command packet')
        if header == 0x206220c6:
            address = (((read(at+4)&0x1ff) << 32) | read(at+8)) << 8
            if address not in targets or original[at+12:at+396] != originals[address]:
                raise ValueError('Inline QMD differs from its original publication')
            target = targets[address]
            put(at+4, (read(at+4)&~0x1ff) | (target >> 40))
            put(at+8, target >> 8)
            data[at+12:at+396] = rebound[address]
        else:
            for i in range(count):
                actual = method+4*(i if opcode == 1 else int(i != 0) if opcode == 5 else 0)
                if sub == 1 and 0x318 <= actual <= 0x49c:
                    raise ValueError('Partial inline QMD update is not a complete descriptor')
                if sub == 1 and actual == 0x2b4:
                    address = read(at+4+i*4) << 8
                    if address not in targets:
                        raise ValueError('PCAS reference is outside its original publication')
                    put(at+4+i*4, targets[address] >> 8)
        at += 4+count*4
    return bytes(data)


def publications(transaction):
    """Separate original compute Programs from independent transport traffic."""
    compute, external = [], []
    for row in transaction['publications']:
        if row.get('caller_transfer') is not None:
            # The producer names an input move supplied by the caller. Its
            # original commands and completion remain external references,
            # including any private driver QMDs used to perform that move.
            external.append(row)
        elif row['qmds'] == 0:
            # A QMD-free submission executes no shader, so it can carry no compute state of its own: `work`
            # (a dispatch method), program references or constant buffers would be dropped from the Program.
            # Its completion packet is different - a copy submission releases the semaphore the next Program
            # waits on, and the external row keeps that packet verbatim. The 64-token prefill capture has 34
            # such submissions per chunk (284-byte pushes, work=false, one completion each).
            if row['work'] or row['program_references'] or row['constant_buffers']:
                raise ValueError('QMD-free submission claims compute state seq=%d' % row['seq'])
            external.append(row)
        else:
            if not row['work'] or row.get('completion') is None:
                raise ValueError('Compute submission lacks its source completion seq=%d' % row['seq'])
            compute.append(row)
    if not compute:
        raise ValueError('Source transaction has no compute Program')
    return compute, external


def prepare(frames, output):
    frames, output = Path(frames), Path(output)
    source = json.loads(frames.read_text())
    if source['format'] != 'modelos-source-program-frames-v1':
        raise ValueError('Unsupported source Program frames')
    output.mkdir(parents=True, exist_ok=True)
    programs = []
    payload = frames.parent / source['payload']
    if payload.resolve() == (output/'programs.bin').resolve():
        raise ValueError('Linked output cannot replace its original recording')
    with payload.open('rb') as recorded, (output / 'programs.bin').open('wb') as linked:
        def read(offset, size):
            if offset < 0 or size < 0 or offset > source['payload_bytes'] - size:
                raise ValueError('Program reference exceeds recorded payload')
            recorded.seek(offset)
            block = recorded.read(size)
            if len(block) != size:
                raise ValueError('Truncated recorded Program')
            return block

        for transaction in source['transactions']:
            qmds, linked_publications = [], []
            compute, external = publications(transaction)
            next_key = 512
            for publication in compute:
                count = publication['qmds']
                raw = read(publication['qmd_offset'], count * DESCRIPTOR.size)
                descriptors, targets, images = relocate(raw, next_key)
                first = len(qmds)
                for index, image in enumerate(images):
                    qmds.append(struct.pack('<Q', next_key + index * 512)+image)
                original = b''.join(read(span['source_offset'], span['bytes'])
                    for span in publication['push'])
                rebound = relocate_commands(original, descriptors, targets, images)
                next_key += count * 512
                row = {k: v for k, v in publication.items()
                    if k not in ('qmd_offset', 'qmd_stride', 'qmds', 'push')}
                row.update(qmd_first=first, qmds=count, commands=rebound)
                linked_publications.append(row)
            linked.write(bytes((-linked.tell()) % 8))
            at = linked.tell()
            linked.write(b''.join(qmds))
            for row in linked_publications:
                commands = row.pop('commands')
                row['push'] = [dict(source_offset=linked.tell(), bytes=len(commands))]
                linked.write(commands)
            program = {k: v for k, v in transaction.items() if k != 'publications'}
            program.update(qmd_offset=at, qmd_stride=DESCRIPTOR.size, qmds=len(qmds),
                publications=linked_publications, external_publications=external)
            programs.append(program)
    result = dict(format='modelos-gpu-programs-v1', source_frames=str(frames.resolve()),
        source_streams=source['source_streams'], source_state=source['source_state'],
        external_payload=str(payload.resolve()),
        payload='programs.bin', payload_bytes=(output / 'programs.bin').stat().st_size,
        reference_namespace='Program-local QMD keys, rebound at Instance preparation',
        programs=programs, boundary='Original publication versions linked offline by typed control fields;  code/data operands and native tails preserved. No model-bank restore, '
            'GPU execution, draft acceptance or serving result. Independent transport submissions '
            'remain source references, not static copies baked into the compute Program.')
    (output / 'image.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frames', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = prepare(args.frames, args.output)
    print(json.dumps(dict(bytes=result['payload_bytes'], programs=[dict(name=p['name'],
        rows=p['rows'], publications=len(p['publications']), qmds=p['qmds'])
        for p in result['programs']], boundary=result['boundary'])))


if __name__ == '__main__':
    main()
