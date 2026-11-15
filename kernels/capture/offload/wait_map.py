#!/usr/bin/env python3
"""Inventory captured spin waits without changing a Program or kernel.

The ABI offsets come from Strata verify_kernels.cu and elementwise.cu.
An OR wait can bypass the flag, and stamped waits write timestamps. The
inventory records these semantics; it does not authorize a plain acquire
replacement or establish GPU memory-visibility/preemption correctness.
"""
import argparse
import collections
import json
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from kernels.capture.offload.window_map import WindowMap


def kind(name):
    for symbol, result in (
        ('wait_flag_ge_stamped_kernel', 'stamped'),
        ('wait_flag_ge_or_kernel', 'conditional'),
        ('wait_flag_ge_kernel', 'plain'),
        ('copy_rows_from_mapped_kernel', 'copy'),
    ):
        if symbol in name:
            return result
    return None


def decode(names, raw):
    kinds = {kind(name) for name in names}
    if not kinds - {None}:
        return None
    # Code heads can alias: do not select the alphabetically first symbol
    # when a different ABI/unknown function has the same captured prefix.
    if len(kinds) != 1:
        return {'kind': 'ambiguous', 'active_wait': None}
    variant = kinds.pop()
    required = {'plain': 12, 'conditional': 24, 'stamped': 32, 'copy': 52}[variant]
    if raw is None or len(raw) < required:
        raise ValueError(f'{variant} needs {required} parameter bytes')
    flag_offset, value_offset = (40, 48) if variant == 'copy' else (0, 8)
    flag = struct.unpack_from('<Q', raw, flag_offset)[0]
    value = struct.unpack_from('<I', raw, value_offset)[0]
    out = dict(kind=variant, flag=flag, value=value,
               flag_parameter_offset=flag_offset, value_parameter_offset=value_offset,
               active_wait=bool(flag and value))
    if variant == 'conditional':
        out['skip'] = struct.unpack_from('<Q', raw, 16)[0]
        out['bypass'] = '*skip == value'
    if variant == 'stamped':
        out['timestamp_in'], out['timestamp_out'] = struct.unpack_from('<QQ', raw, 16)
    if variant == 'copy':
        out['retains_copy_kernel'] = True
    return out


def inventory(mapper):
    rows = []
    for q in mapper.qmds():
        head = mapper.read(mapper.program_objects, mapper.program_bin, q['program'], 96)
        names = sorted(mapper.heads.get(head, {'?'}))
        decoded = decode(names, mapper.params(q, 64))
        if decoded is not None:
            rows.append(dict(qmd=q['index'], program=q['program'], cb0=q['cb0'],
                             kernel_matches=names, **decoded))
    return dict(boundary='Read-only captured code-head/parameter ABI inventory; no GPU execution or replacement validation',
                template=mapper.template['name'], total_qmds=mapper.template['qmds'],
                counts=dict(collections.Counter(row['kind'] for row in rows)),
                active_waits=sum(row['active_wait'] is True for row in rows), launches=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--family', type=Path, required=True)
    p.add_argument('--programs', type=Path, help='Actual code bank if it differs from family/programs')
    p.add_argument('--cubins', type=Path, required=True)
    p.add_argument('--template', required=True)
    a = p.parse_args()
    mapper = WindowMap(a.family, a.cubins, a.template, programs=a.programs)
    result = inventory(mapper)
    result['inputs'] = dict(family=str(a.family), programs=str(a.programs or a.family/'programs'), cubins=str(a.cubins))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
