"""Rebuild selected native Program inputs from explicit original sources.

The normal ELF packer consumes the resulting entries. This reader compares
full original modules, never regenerates device instructions or launch data.
"""
import json
from pathlib import Path
from kernels.capture.image.native_image import copy_input, rotary_rows
from kernels.capture.source_weights import Compare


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
        for row in model['layout']['programs']:
            stream.seek(row['offset'])
            original = stream.read(row['bytes'])
            if len(original) != row['bytes'] or original[:4] != b'\x7fELF':
                raise ValueError('Truncated/non-ELF selected Program')
            choices = [explicit[row['role']]] if explicit else candidates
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
            from kernels.capture.image.vllm_image import admit_rotary
            manifest = Path(model['rotary_producer']['manifest'])
            path, _, _ = admit_rotary(manifest.parent, model['configuration'])
            copy_input(path, sink)
        else:
            for chunk in rotary_rows(model['configuration']):
                sink.write(chunk)
        if sink.bytes != image['rope_bytes']:
            raise ValueError('Rebuilt rotary length differs from selected Image')
    result = dict(entries=entries, program_bytes_compared=compared,
        rotary_bytes_compared=sink.bytes, pass_=True,
        boundary='Exact complete source ELF and original rotary producer bytes; no model Image write, GPU context, guest or inference')
    if 'family' in image:result['family']=image['family']
    (output/'programs-inputs.json').write_text(json.dumps(result, indent=2)+'\n')
    return result
