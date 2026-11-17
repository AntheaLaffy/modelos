"""Bind source Program code and linked globals to the canonical Image input.

Whole allocation copies are bounded streams. Engine-owned state is recorded
as an external dependency; it is never relabeled as immutable program data.
"""
import argparse
import json
import os
from pathlib import Path
import struct
import subprocess

from kernels.capture.offload.capture_frames import Checkpoint


def storage(pre, memory):
    item = next(v for v in pre.state['allocations'] if v['memory'] == memory)
    size = struct.unpack_from('<Q', bytes.fromhex(item['params']), 64)[0]
    aliases = [dict(va=v['va'], bytes=v['bytes'], offset=v['offset'])
               for v in pre.state['gpu_mappings'] if v['memory'] == memory]
    return size, aliases


def model_owned(image, pre, memory):
    maps = [v for v in pre.state['gpu_mappings'] if v['memory'] == memory]
    views = [v for v in pre.views.values() if v.get('memory') == memory]
    for obj in image['model_memory'].get(pre.state['label'], []):
        lo, hi = obj['address'], obj['address'] + obj['bytes']
        ranges = [(v['cpu'], v['cpu']+v['bytes']) for v in views] if obj['host'] else [
            (v['va'], v['va']+v['bytes']) for v in maps]
        if any(start < hi and lo < end for start, end in ranges):
            return True
    return False

def binding(pre, post, address, size):
    """The mapping a reference is live in: the `before` checkpoint's, else the `after` one's."""
    for checkpoint in (pre, post):
        try:
            return checkpoint.gpu_binding(address, size)
        except ValueError:
            continue
    raise ValueError('Unbound source command VA: %x bytes=%d' % (address, size))


def prepare(frames, output):
    frames = Path(frames)
    graph = json.loads((frames / 'image.json').read_text())
    image = json.loads(Path(graph['source_state']).read_text())
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    banks, entries, references, external = {}, set(), [], []
    with (output / 'programs.bin').open('w+b') as payload:
        for transaction in graph['transactions']:
            with Checkpoint(image, transaction['before']) as pre, Checkpoint(image, transaction['after']) as post:
                selected = set()
                for publication in transaction['publications']:
                    for address in publication['program_references']:
                        # A chunk may map a pool after its own `before` checkpoint, so a linked-global
                        # reference binds against the span it is live in: `before` first, then `after`.
                        memory, offset = binding(pre, post, address, 128)
                        selected.add(memory)
                        entries.add((memory, offset, address))
                    for constant in publication['constant_buffers']:
                        if constant['slot'] != 4 or not constant['bytes']:
                            continue
                        table = pre.gpu(constant['va'], constant['bytes'])
                        for offset in range(0, len(table)-7, 8):
                            pointer = struct.unpack_from('<Q', table, offset)[0]
                            if not pointer:
                                continue
                            mapping = next((v for v in pre.state['gpu_mappings']
                                if v['va'] <= pointer < v['va']+v['bytes']), None)
                            if mapping is None:
                                external.append(dict(transaction=transaction['name'], cb4=constant['va'],
                                    slot=offset, pointer=pointer, kind='unmapped reference'))
                                continue
                            memory = mapping['memory']
                            reference = dict(transaction=transaction['name'], cb4=constant['va'],
                                slot=offset, pointer=pointer, memory=memory,
                                offset=mapping['offset']+pointer-mapping['va'])
                            if model_owned(image, pre, memory):
                                external.append(dict(reference, kind='model-owned backing'))
                            else:
                                references.append(reference)
                                selected.add(memory)
                for memory in sorted(selected):
                    # A pool the chunk itself creates exists only in `after`; its bytes are written from the
                    # checkpoint that owns the allocation, and it has no earlier version to differ from.
                    owner = pre if any(v['memory'] == memory for v in pre.state['allocations']) else post
                    size, aliases = storage(owner, memory)
                    if model_owned(image, owner, memory):
                        external.append(dict(transaction=transaction['name'], memory=memory,
                            kind='program reference into model-owned backing'))
                        continue
                    fresh = memory not in banks
                    start = payload.tell() if fresh else banks[memory]['source_offset']
                    changed = prior_changed = 0
                    for offset in range(0, size, 65536):
                        count = min(65536, size-offset)
                        before = owner.read(memory, offset, count)
                        after = post.read(memory, offset, count)
                        if owner is pre:
                            changed += sum(a != b for a, b in zip(before, after))
                        if fresh:
                            payload.write(before)
                        else:
                            payload.flush()
                            prior = os.pread(payload.fileno(), count, start+offset)
                            prior_changed += sum(a != b for a, b in zip(prior, before))
                    if fresh:
                        banks[memory] = dict(allocation=memory, kind='program', bytes=size,
                            source_offset=start, aliases=aliases, checked_templates=[],
                            reference_mismatched_bytes=0, template_mismatched_bytes=0)
                    bank = banks[memory]
                    bank['checked_templates'].append(transaction['name'])
                    bank['reference_mismatched_bytes'] += changed
                    bank['template_mismatched_bytes'] += prior_changed
    result = dict(format='modelos-strata-program-objects-v1',
        producer_commit=subprocess.check_output(['git', '-C', str(Path(__file__).resolve().parents[3]),
                                                'rev-parse', 'HEAD'], text=True).strip(),
        source_frames=str(frames.resolve()), source_state=graph['source_state'],
        payload='programs.bin', payload_bytes=(output / 'programs.bin').stat().st_size,
        objects=list(banks.values()), entries=[dict(allocation=m, offset=o, va=v) for m, o, v in sorted(entries)],
        global_references=references, external_references=external,
        boundary='Actual source code and nonmodel linked-global banks with original aliases; '
                 'byte version differences and external dependencies are observations; '
                 'no model state restore, GPU launch or serving qualification')
    (output / 'image.json').write_text(json.dumps(result, indent=2)+'\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frames', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = prepare(args.frames, args.output)
    print(json.dumps(dict(bytes=result['payload_bytes'], objects=len(result['objects']),
        entries=len(result['entries']), external_references=len(result['external_references']),
        mismatched_bytes=sum(v['reference_mismatched_bytes']+v['template_mismatched_bytes'] for v in result['objects']),
        boundary=result['boundary'])))


if __name__ == '__main__':
    main()
