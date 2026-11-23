"""Retire the four unused custom suffix modules from a derived native input.

Run only while holding the canonical build lock, with no native job using it.
Original descriptors and removed bytes become permanent diagnostic evidence.
No retained tensor, rotary row, original ELF, or offset is changed.
"""
import argparse
import json
import os
from pathlib import Path
from kernels.capture.image.native_image import HEADER, PAGE, align

ROLES = frozenset('gemm_unsplit_output gemm_unsplit_down gemm_unsplit_qkv gemm_unsplit_gate_up'.split())


def retire(directory, evidence):
    directory, evidence = Path(directory), Path(evidence)
    manifest_path = directory / 'image.json'
    original = manifest_path.read_bytes()
    manifest = json.loads(original)
    layout = manifest['layout']
    removed = [p for p in layout['programs'] if p['role'] in ROLES]
    if len(removed) != 4 or {p['role'] for p in removed} != ROLES or any(p['entry'] != 'unsplit' for p in removed):
        raise ValueError('Expected exactly the four retired suffix modules')
    kept = [p for p in layout['programs'] if p['role'] not in ROLES]
    end = align(max(p['offset'] + p['bytes'] for p in kept))
    if any(p['offset'] < end for p in removed) or any(t['offset'] + t['bytes'] > end for t in layout['tensors']):
        raise ValueError('Retired modules are not a disjoint suffix')
    payload = directory / manifest['payload']['file']
    if payload.parent != directory or payload.is_symlink() or payload.stat().st_size != layout['bytes'] or manifest['payload']['bytes'] != layout['bytes']:
        raise ValueError('Native input extent differs')
    with payload.open('rb') as stream:
        header = list(HEADER.unpack(stream.read(HEADER.size)))
    if header[:3] != [b'MOSNAT01', 2, PAGE] or header[3] != layout['bytes'] or header[14] != len(layout['programs']):
        raise ValueError('Native header differs')
    if header[8:10] != [layout['programs_offset'], layout['programs_bytes']]:
        raise ValueError('Native program extent differs')
    # Exactly two things below change: the header's first 512 bytes, and the
    # file's length. Every retained byte past the header is untouched by
    # construction, so the check is of what this tool actually writes — no
    # digest of the file, which quote 140 forbids.
    # Both reads below compare the same span: the retained bytes after the
    # header, up to end. Reading a fixed 1 MiB before truncation and the same
    # size afterwards compared 1 MiB of a longer file with what survives of a
    # shorter one, so any input whose retained span is under 1 MiB failed.
    retained_bytes = min(1 << 20, end - HEADER.size)
    with payload.open('rb') as stream:
        stream.seek(HEADER.size)
        retained_head = stream.read(retained_bytes)
    evidence.mkdir(parents=True, exist_ok=False)
    (evidence / 'before-image.json').write_bytes(original)
    with payload.open('rb') as stream:
        stream.seek(end)
        (evidence / 'retired-tail.bin').write_bytes(stream.read())
    # A durable intent and original bytes precede this derived-input mutation.
    report = dict(status='prepared', directory=str(directory),
                  retained_start=HEADER.size, retained_end=end,
                  retained_bytes=end - HEADER.size, retired=removed,
                  previous_bytes=layout['bytes'], bytes=end,
                  boundary='Unused custom build inputs removed; no retained GPU bytes changed; native rebuild and numerical/performance qualification pending.')
    receipt = evidence / 'retirement.json'
    receipt.write_text(json.dumps(report, indent=2) + '\n')
    header[3], header[9], header[14] = end, end - layout['programs_offset'], len(kept)
    with payload.open('r+b') as stream:
        stream.seek(0)
        stream.write(HEADER.pack(*header))
        stream.truncate(end)
        stream.flush()
        os.fsync(stream.fileno())
    with payload.open('rb') as stream:
        if stream.seek(0, 2) != end:
            raise ValueError('Retired file is not the retained length')
        stream.seek(HEADER.size)
        if stream.read(retained_bytes) != retained_head:
            raise ValueError('Retained native bytes changed')
    layout.update(bytes=end, programs_bytes=header[9], programs=kept)
    manifest['payload']['bytes'] = end
    manifest['retirement_evidence'] = str(receipt)
    temporary = manifest_path.with_suffix('.next')
    temporary.write_text(json.dumps(manifest, indent=2) + '\n')
    temporary.replace(manifest_path)
    report['status'] = 'retired'
    receipt.write_text(json.dumps(report, indent=2) + '\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('evidence', type=Path)
    args = parser.parse_args()
    print(json.dumps(retire(args.directory, args.evidence)))
