"""Preserve captured versions of dependent command descriptors between programs.

NVIDIA QMD-v5's two enabled dependency pointers (clcec0qmd.h) identify
command state. Descriptor bytes are copied verbatim, including their captured
dependency counters. No kernel, parameter, packet or dependency is generated.
"""
import importlib.util
import sys
from pathlib import Path


def versions(image, streams, programs):
    here = Path(__file__).resolve()
    sys.path.insert(0, str(here.parents[1]))
    from normalize import find_qmd
    spec = importlib.util.spec_from_file_location('command_snapshot', here.parents[2] / 'kernels/image-state.py')
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    base = image['checkpoints'][0]
    cache = {}

    def read(state, address):
        key = state['label'], address
        if key not in cache:
            cache[key] = reader.gpu_bytes(image, state, address, 384)
        return cache[key]

    def field(data, high, low):
        return (int.from_bytes(data, 'little') >> low) & ((1 << (high - low + 1)) - 1)

    result = []
    changed = set()
    for program in programs:
        capture = program['captures'][0]
        before = next(s for s in image['checkpoints'] if s['label'] == capture['label'] + '-before')
        after = next(s for s in image['checkpoints'] if s['label'] == capture['label'] + '-after')
        roots = set()
        queue = []
        for submission in streams['launches'][program['first']:program['first'] + program['count']]:
            for entry in submission['entries']:
                for _, descriptor, address in find_qmd(bytes.fromhex(entry['bytes']), any_geometry=True):
                    # Inline uploads are already restored by their submissions.
                    roots.add(address)
                    queue.append((address, descriptor))
        seen = set()
        commands = {}
        while queue:
            address, descriptor = queue.pop()
            if (address, descriptor) in seen:
                continue
            seen.add((address, descriptor))
            assert field(descriptor, 471, 468) == 5, ('Unsupported linked QMD', hex(address))
            for i in range(2):
                if not field(descriptor, 336 + 8 * i, 336 + 8 * i):
                    continue
                child = field(descriptor, 415 + 32 * i, 384 + 32 * i) << 8
                if child in roots:
                    # Every captured inline version is already in the queue.
                    continue
                # The first replay can upload new graph descriptors lazily.
                # For an existing descriptor use its actual pre-launch state,
                # not another program's final snapshot or its completed state.
                present = any(m['va'] <= child and child + 384 <= m['va'] + m['bytes']
                              for m in before['gpu_mappings'])
                data = read(before, child) if present else read(after, child)
                if field(data, 471, 468) != 5:
                    data = read(after, child)
                assert field(data, 471, 468) == 5, ('Uncaptured linked QMD', hex(child))
                commands[child] = data
                if data != read(base, child):
                    changed.add(child)
                queue.append((child, data))
        result.append(commands)
    # A version equal to the initial snapshot must also be restored if another
    # program changes that address. Include every reached version of such state.
    return [{address: data for address, data in commands.items() if address in changed}
            for commands in result]
