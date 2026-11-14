"""Link publication-versioned recordings into an Instance-relocatable Program.

QMD addresses in this artifact are Program-local relocation keys. Each source
publication receives its own keys even when the recording reused GPU storage.
Only typed QMD links and command references change; the canonical C relocator
preserves code, data operands, counter addresses and native completion tails.
"""
import argparse
import ctypes as c
import json
from pathlib import Path
import struct
import subprocess


class Descriptor(c.Structure):
    _fields_ = [('address', c.c_uint64), ('words', c.c_uint32 * 96)]


def relocator(output):
    root = Path(__file__).resolve().parents[2]
    library = output / 'relocator.so'
    subprocess.run(['cc', '-shared', '-fPIC', '-std=gnu11', '-O2', '-I', str(root),
        str(root / 'serve/offload/graph-relocate.c'), '-o', str(library)], check=True)
    native = c.CDLL(str(library.resolve()))
    native.mos_strata_graph_qmds.argtypes = [c.POINTER(Descriptor), c.c_uint32,
        c.c_uint64, c.c_void_p, c.c_uint64]
    native.mos_strata_graph_qmds.restype = c.c_int
    native.mos_strata_graph_push.argtypes = [c.POINTER(Descriptor), c.c_uint32,
        c.c_uint64, c.c_void_p, c.c_uint32, c.c_void_p, c.c_uint64]
    native.mos_strata_graph_push.restype = c.c_int
    return native


def publications(transaction):
    """Separate original compute Programs from independent transport traffic."""
    compute, external = [], []
    for row in transaction['publications']:
        if row['qmds'] == 0:
            if row['work'] or row.get('completion') is not None or row['program_references'] or row['constant_buffers']:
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
    native = relocator(output)
    programs = []
    payload = frames.parent / source['payload']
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
                raw = read(publication['qmd_offset'], count * c.sizeof(Descriptor))
                descriptors = (Descriptor * count).from_buffer_copy(raw)
                targets = c.create_string_buffer(count * 512)
                rc = native.mos_strata_graph_qmds(descriptors, count, next_key,
                    targets, len(targets))
                if rc:
                    raise ValueError('QMD relocation seq=%d status=%d' % (publication['seq'], rc))
                first = len(qmds)
                for index in range(count):
                    qmds.append(struct.pack('<Q', next_key + index * 512)
                        + targets.raw[index * 512:index * 512 + 384])
                commands = b''.join(read(span['source_offset'], span['bytes'])
                    for span in publication['push'])
                original = c.create_string_buffer(commands)
                rebound = c.create_string_buffer(len(commands))
                rc = native.mos_strata_graph_push(descriptors, count, next_key,
                    original, len(commands), rebound, len(rebound))
                if rc:
                    raise ValueError('Command relocation seq=%d status=%d' % (publication['seq'], rc))
                next_key += count * 512
                row = {k: v for k, v in publication.items()
                    if k not in ('qmd_offset', 'qmd_stride', 'qmds', 'push')}
                row.update(qmd_first=first, qmds=count, commands=rebound.raw)
                linked_publications.append(row)
            linked.write(bytes((-linked.tell()) % 8))
            at = linked.tell()
            linked.write(b''.join(qmds))
            for row in linked_publications:
                commands = row.pop('commands')
                row['push'] = [dict(source_offset=linked.tell(), bytes=len(commands))]
                linked.write(commands)
            program = {k: v for k, v in transaction.items() if k != 'publications'}
            program.update(qmd_offset=at, qmd_stride=c.sizeof(Descriptor), qmds=len(qmds),
                publications=linked_publications, external_publications=external)
            programs.append(program)
    result = dict(format='modelos-gpu-programs-v1', source_frames=str(frames.resolve()),
        source_streams=source['source_streams'], source_state=source['source_state'],
        external_payload=str(payload.resolve()),
        payload='programs.bin', payload_bytes=(output / 'programs.bin').stat().st_size,
        reference_namespace='Program-local QMD keys, rebound at Instance preparation',
        programs=programs, boundary='Original publication versions linked by the canonical C '
            'relocator; code/data operands and native tails preserved. No model-bank restore, '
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
