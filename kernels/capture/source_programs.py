"""Rebuild selected native Program inputs from explicit original sources.

The normal ELF packer consumes the resulting entries. This reader compares
full original modules, never regenerates device instructions or launch data.
"""
import json
import os
from pathlib import Path
from kernels.capture.image.native_image import copy_input, rotary_rows, align
from kernels.capture.image.native_descriptor import read_published, encode as encode_directory
from kernels.capture.source_weights import Compare


def record(directory, roles, output):
    """Retain opaque original ELF inputs whose earlier packaging cache is gone.

    The Image is the observed binary source; this records no claim about an
    unavailable upstream compilation/capture producer. Never synthesize code.
    """
    directory, output = Path(directory), Path(output)
    model = json.loads((directory/'image.json').read_text())
    rows = {row['role']:row for row in model['layout']['programs']}
    if not roles or len(set(roles)) != len(roles) or any(role not in rows for role in roles):
        raise ValueError('Requested original Image roles are absent/duplicate')
    output.mkdir(parents=True, exist_ok=False)
    programs = []
    image = directory/model['payload']['file']
    observed = image.stat()
    with image.open('rb') as stream:
        for role in roles:
            row = rows[role]
            stream.seek(row['offset'])
            data = stream.read(row['bytes'])
            if len(data) != row['bytes'] or data[:4] != b'\x7fELF' or row['entry'].encode()+b'\0' not in data:
                raise ValueError('Invalid original Image ELF: '+role)
            path = output/(str(len(programs))+'.cubin')
            with path.open('xb') as destination: destination.write(data)
            programs.append(dict(row, provenance=dict(input=str(path), source_image=str(image),
                offset=row['offset'], bytes=row['bytes'],
                boundary='Opaque original Image ELF observation; no fresh source compilation/capture origin claim')))
    receipt = dict(programs=programs, image=str(image),
        source_identity=dict(device=observed.st_dev,inode=observed.st_ino,
                             bytes=observed.st_size,modified_ns=observed.st_mtime_ns),
        boundary='Retained original module data only; no Image copy or generated device code')
    (output/'records.json').write_text(json.dumps(receipt,indent=2)+'\n')
    return receipt


def prepare(directory, sources, output):
    directory, output = Path(directory), Path(output)
    model = json.loads((directory/'image.json').read_text())
    recipe = json.loads(Path(sources).read_text())
    output.mkdir(parents=True, exist_ok=False)
    candidates = []
    for root in recipe.get('directories', []):
        candidates.extend(sorted(Path(root).glob('*.cubin')))
    explicit = {}
    if recipe.get('program_manifest'):
        source = json.loads(Path(recipe['program_manifest']).read_text())
        explicit = {row['role']:Path(row['provenance']['input'])
                    for row in source['programs']}
    if recipe.get('compile_upstream'):
        from kernels.capture.image.native_compile import upstream
        candidates.extend(row['path'] for row in upstream(output, model['configuration']))
    # Preserve source files and capture provenance; only the generated entries
    # manifest is new. No program-bank or model Image copy is needed to check.
    disk = directory/model['payload']['file']
    entries, compared = [], 0
    with disk.open('rb') as stream:
        read_published(model, stream)
        for row in model['layout']['programs']:
            stream.seek(row['offset'])
            original = stream.read(row['bytes'])
            if len(original) != row['bytes'] or original[:4] != b'\x7fELF':
                raise ValueError('Truncated/non-ELF selected Program')
            choices = [explicit[row['role']]] if row['role'] in explicit else candidates
            found = None
            for path in choices:
                if path.stat().st_size != len(original): continue
                if path.read_bytes() == original:
                    found = path
                    break
            if found is None:
                raise ValueError('Original Program source missing or differs: '+row['role'])
            if row['entry'].encode()+b'\0' not in original:
                raise ValueError('Original Program entry is absent: '+row['role'])
            entries.append(dict(row, path=str(found),
                provenance=dict(input=str(found), boundary='Entire original ELF matched selected Image bytes')))
            compared += len(original)
        image = model['layout']
        stream.seek(image['rope_offset'])
        sink = Compare(stream)
        if model.get('rotary_producer'):
            from kernels.capture.image.paged_image import admit_rotary
            manifest = Path(model['rotary_producer']['manifest'])
            path, _, _ = admit_rotary(manifest.parent, model['configuration'])
            copy_input(path, sink)
        else:
            for chunk in rotary_rows(model['configuration']):
                sink.write(chunk)
        if sink.bytes != image['rope_bytes']:
            raise ValueError('Rebuilt rotary length differs from selected Image')
        padding_bytes = 0
        directory_at = align(image['programs_offset']+image['programs_bytes'])
        directory_end = directory_at+len(encode_directory(model))
        gaps = [(image['weights_offset']+image['weights_bytes'],image['rope_offset']),
                (image['rope_offset']+image['rope_bytes'],image['programs_offset']),
                (image['programs_offset']+image['programs_bytes'],directory_at),
                (directory_end,image['bytes'])]
        for start, end in gaps:
            if end < start: raise ValueError('Overlapping original model banks')
            stream.seek(start)
            while start < end:
                count = min(end-start,1<<20)
                if stream.read(count) != bytes(count):
                    raise ValueError('Original inter-bank padding is not reproducible zero data')
                padding_bytes += count
                start += count
    # Keep the original module-sharing graph when invoking the sole packer.
    # Hardlink aliases are build inputs to its path-based sharing key; no
    # source bytes, model Image or private source checkout is copied.
    from kernels.capture.image.native_programs import pack
    aliases = output/'modules'
    aliases.mkdir()
    inputs, shared = [], {}
    for entry in entries:
        offset = entry['offset']
        if offset not in shared:
            alias = aliases/(str(len(shared))+'.cubin')
            os.link(entry['path'], alias)
            shared[offset] = alias
        inputs.append(dict(entry, path=shared[offset]))
    packed = pack(inputs, output/'programs', family=model['layout'].get('family'))
    base = model['layout']['programs_offset']
    for old, new in zip(model['layout']['programs'], packed['programs']):
        if old['offset']-base != new['offset'] or old['bytes'] != new['bytes']:
            raise ValueError('Repacked original module geometry differs: '+old['role'])
    padding = model['layout']['programs_bytes']-packed['payload']['bytes']
    if not 0 <= padding < 4096:
        raise ValueError('Original Program bank has unsupported trailing padding')
    payload = output/'programs/programs.bin'
    with payload.open('ab') as stream: stream.write(bytes(padding))
    packed['payload']['bytes'] += padding
    (output/'programs/programs.json').write_text(json.dumps(packed,indent=2)+'\n')
    with disk.open('rb') as stream:
        stream.seek(base)
        bank = Compare(stream)
        copy_input(payload, bank)
    if bank.bytes != model['layout']['programs_bytes']:
        raise ValueError('Repacked original Program bank extent differs')
    result = dict(entries=entries, program_bytes_compared=compared,
        rotary_bytes_compared=sink.bytes, rebuilt_programs=str(output/'programs'),
        complete_program_bank_bytes=bank.bytes, inter_bank_padding_bytes=padding_bytes, pass_=True,
        boundary='Exact complete source ELF and original rotary producer bytes; no model Image write, GPU context, guest or inference')
    if 'family' in image:result['family']=image['family']
    (output/'programs-inputs.json').write_text(json.dumps(result, indent=2)+'\n')
    return result
