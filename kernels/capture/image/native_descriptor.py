"""Self-describing native model inputs, independent of a kernel build.

The version-2 disk header has extents, but no geometry or descriptor names.
Version 3 retains those extents and adds a typed directory after the original
program bank. References are offsets into this immutable directory, never host
pointers or GPU addresses. Kernel ABI admission remains the owner's job.
"""
import json
from pathlib import Path
import struct

from kernels.capture.image.native_programs import module_origin

MAGIC = b'MOSNDS01'
LOCATOR_MAGIC = b'MOSDESC1'
LOCATOR = struct.Struct('<8sQQII')
# total, catalogue key, then geometry, demand, tables and string coordinates.
FIELDS = ('family', 'layers', 'hidden', 'intermediate', 'query_heads', 'kv_heads',
          'head_dim', 'vocab', 'epsilon_bits', 'sequence', 'output', 'batch',
          'rows', 'kv_slots', 'attention_backend', 'attention_maximum', 'name',
          'tensor_count', 'program_count', 'tensors', 'programs', 'strings')
HEADER = struct.Struct('<8sIIQQ' + 'I' * len(FIELDS))
TENSOR = struct.Struct('<IIQQIII4x')  # name, flags, extent, shape, dtype
PROGRAM = struct.Struct('<IIIIQQIIII')  # strings, flags, extent, launch ABI


def _u32(value):
    if type(value) is not int or not 0 <= value <= 0xffffffff:
        raise ValueError('Native descriptor field exceeds u32')
    return value


def encode(manifest):
    """Serialize semantic input data; does not compile or alter any module."""
    from kernels.capture.image.native_image import serving_capacity, execution_policy
    layout = manifest['layout']
    config = manifest['configuration']
    capacity = serving_capacity(manifest)
    family = layout.get('family')
    if family is not None:
        raise ValueError('Only the shared native Qwen Program format is supported')
    tensors, programs = layout['tensors'], layout['programs']
    tensor_at = HEADER.size
    program_at = tensor_at + TENSOR.size * len(tensors)
    strings_at = program_at + PROGRAM.size * len(programs)
    strings = bytearray(b'\0')  # offset zero means absent, not an empty name
    names = {}

    def string(value, *, optional=False):
        if value is None and optional:
            return 0
        if not isinstance(value, str) or not value or '\0' in value:
            raise ValueError('Missing or invalid native descriptor string')
        if value not in names:
            names[value] = strings_at + len(strings)
            strings.extend(value.encode('utf-8') + b'\0')
        return names[value]

    def extent(row, *, program=False):
        at, size = row['offset'], row['bytes']
        banks = ([(layout['programs_offset'], layout['programs_bytes'])] if program else
                 [(layout['weights_offset'], layout['weights_bytes']),
                  (layout['rope_offset'], layout['rope_bytes'])])
        if (any(type(v) is not int for v in (at, size)) or size <= 0 or
                not any(lo <= at <= lo+count and size <= lo+count-at for lo, count in banks)):
            raise ValueError('Native descriptor input extent is outside its bank')
        return at, size

    tensor_rows = []
    inline_rows = []
    seen = set()
    for row in tensors:
        name = row['name']
        if name in seen:
            raise ValueError('Duplicate native tensor name')
        seen.add(name)
        if row['dtype']=='RAW':
            # No arithmetic shape is asserted by the common Image directory.
            # The model's immutable schema owns dtype/rank/strides/aliases.
            rows,cols,dtype=0,0,2
        else:
            shape = row['shape']
            if len(shape) not in (1, 2) or any(type(v) is not int or v <= 0 for v in shape):
                raise ValueError('Unsupported native tensor shape')
            rows, cols = (1, shape[0]) if len(shape) == 1 else shape
            dtype = {'BF16': 0, 'F32': 1}.get(row['dtype'])
            if dtype is None or row['bytes'] != rows * cols * (2 if dtype == 0 else 4):
                raise ValueError('Native tensor type/shape byte count differs')
        tensor_rows.append(TENSOR.pack(string(name), 0, *extent(row),
                                      _u32(rows), _u32(cols), dtype))
        if 'inline_bytes' in row:
            if dtype!=2 or not isinstance(row['inline_bytes'],str):
                raise ValueError('Only RAW input bytes can have an inline CPU view')
            raw=bytes.fromhex(row['inline_bytes'])
            if len(raw)!=row['bytes']:
                raise ValueError('Inline CPU view differs from its input byte extent')
            inline_rows.append((len(tensor_rows)-1,raw))
    program_rows = []
    seen = set()
    for row in programs:
        role = row['role']
        if role in seen:
            raise ValueError('Duplicate native program role')
        seen.add(role)
        function = role in ('assertfail', 'assertfail_asm')
        program_rows.append(PROGRAM.pack(string(role), string(row['entry']),
            string(module_origin(row), optional=True), int(function), *extent(row, program=True),
            _u32(row.get('max_sequences', 0)), _u32(row.get('dynamic_shared', 0)), 0, 0))
    # A family/model_type is not a catalogue identity. In particular both
    # Qwen checkpoints have model_type=qwen3; never alias them by default.
    catalog = manifest.get('catalog')
    if not isinstance(catalog, dict) or 'key' not in catalog or 'name' not in catalog:
        raise ValueError('Runtime model directory requires explicit catalogue identity')
    name = string(catalog['name'])
    key = catalog['key']
    if type(key) is not int or not 0 < key <= 0xffffffffffffffff:
        raise ValueError('Invalid native catalogue key')
    values = dict(family=0, layers=config['num_hidden_layers'],
        hidden=config['hidden_size'], intermediate=config['intermediate_size'],
        query_heads=config['num_attention_heads'], kv_heads=config['num_key_value_heads'],
        head_dim=config['head_dim'], vocab=capacity['vocab'],
        epsilon_bits=struct.unpack('<I', struct.pack('<f', config.get('rms_norm_eps', 1e-6)))[0],
        sequence=capacity['sequence'], output=capacity['output'], batch=capacity['batch'],
        rows=capacity['rows'], kv_slots=capacity['kv_slots'], attention_backend=1,
        attention_maximum=execution_policy(manifest)['max_kv_splits'], name=name,
        tensor_count=len(tensors), program_count=len(programs), tensors=tensor_at,
        programs=program_at, strings=strings_at)
    for field in FIELDS:
        _u32(values[field])
    if (any(not values[n] for n in ('layers', 'hidden', 'intermediate', 'query_heads',
                                   'kv_heads', 'head_dim', 'vocab', 'attention_maximum')) or
            values['query_heads'] % values['kv_heads'] or capacity['sequence'] < 2 or
            not 0 < capacity['output'] < capacity['sequence'] or not capacity['batch'] or
            not capacity['rows'] or capacity['kv_slots'] < 17 or
            (values['epsilon_bits'] & 0x7f800000) == 0x7f800000 or
            not values['epsilon_bits'] or values['epsilon_bits'] >> 31):
        raise ValueError('Invalid native geometry or serving capacity')
    inline = bytearray()
    for index,raw in inline_rows:
        at=_u32(strings_at+len(strings)+len(inline))
        row=bytearray(tensor_rows[index]);struct.pack_into('<I',row,4,1)
        # Same 40-byte TensorRecord: the formerly reserved final word is an
        # optional directory-relative offset. The bank extent is unchanged.
        struct.pack_into('<I',row,36,at);tensor_rows[index]=bytes(row);inline+=raw
    total = strings_at + len(strings) + len(inline)
    if total > 0xffffffff:
        raise ValueError('Native descriptor exceeds offset address space')
    return (HEADER.pack(MAGIC, 1, HEADER.size, total, key,
                        *(_u32(values[n]) for n in FIELDS)) +
            b''.join(tensor_rows) + b''.join(program_rows) + strings + inline)


def publication(manifest, original_header):
    """Return a v3 header page and metadata tail, preserving old bank offsets.

    The caller publishes a new immutable model input. Never overwrite an old
    model input or use a build-time generated descriptor as runtime identity.
    """
    from kernels.capture.image.native_image import HEADER as IMAGE_HEADER, PAGE, align, execution_policy
    old = list(IMAGE_HEADER.unpack(original_header))
    layout = manifest['layout']
    if (old[:3] != [b'MOSNAT01', 2, PAGE] or old[3] != layout['bytes'] or
            old[13:15] != [len(layout['tensors']), len(layout['programs'])]):
        raise ValueError('Descriptor publication requires matching version-2 input')
    for index, field in enumerate(('weights_offset', 'weights_bytes', 'rope_offset',
                                  'rope_bytes', 'programs_offset', 'programs_bytes'), 4):
        if old[index] != layout[field]:
            raise ValueError('Descriptor publication changes an input bank')
    if any(old[i] != bytes(32) for i in (10, 11, 12, 17)):
        raise ValueError('Unsupported reserved model header fields')
    if old[15:17] != [1, execution_policy(manifest)['max_kv_splits']]:
        raise ValueError('Descriptor numerical policy differs from model header')
    descriptor = encode(manifest)
    at = align(layout['programs_offset'] + layout['programs_bytes'])
    if at != old[3]:
        raise ValueError('Unexpected model payload tail')
    old[1] = 3
    old[3] = align(at + len(descriptor))
    header = IMAGE_HEADER.pack(*old)
    locator = LOCATOR.pack(LOCATOR_MAGIC, at, len(descriptor), 1, 0)
    page = (header + locator).ljust(PAGE, b'\0')
    return page, descriptor, dict(offset=at, bytes=len(descriptor), image_bytes=old[3])


def append_to_unpublished(stream, manifest):
    """Write only a producer-owned, unpublished output, before atomic rename."""
    from kernels.capture.image.native_image import HEADER as IMAGE_HEADER
    stream.seek(0, 2)
    if stream.tell() != manifest['layout']['bytes']:
        raise ValueError('Native input size changed before descriptor publication')
    stream.seek(0)
    page, data, info = publication(manifest, stream.read(IMAGE_HEADER.size))
    stream.seek(info['offset'])
    stream.write(data)
    stream.write(bytes(info['image_bytes'] - stream.tell()))
    stream.seek(0)
    stream.write(page)
    return dict(manifest, layout=dict(manifest['layout'], bytes=info['image_bytes']),
                payload=dict(manifest['payload'], bytes=info['image_bytes']),
                runtime_descriptor=dict(format='modelos-native-descriptor-v1',
                                        offset=info['offset'], bytes=info['bytes']))


def read_published(manifest, stream):
    """Read the model header and check a v3 bootstrap against its own disk.

    The transitional builder still generates a bootstrap descriptor. Ensure
    it represents the directory actually published on that model disk, rather
    than silently replacing its identity with a build-only catalogue overlay.
    Runtime activation performs its independent C parsing and ABI admission.
    """
    from kernels.capture.image.native_image import HEADER as IMAGE_HEADER, PAGE, align, execution_policy
    position = stream.tell()
    try:
        stream.seek(0)
        header = stream.read(IMAGE_HEADER.size)
        if len(header) != IMAGE_HEADER.size:
            raise ValueError('Truncated native model header')
        values = list(IMAGE_HEADER.unpack(header))
        if values[1] != 3:
            return header  # A legacy transport header has no runtime directory.
        layout = manifest['layout']
        old_bytes = align(layout['programs_offset'] + layout['programs_bytes'])
        old = list(values)
        old[1], old[3] = 2, old_bytes
        base = dict(manifest, layout=dict(layout, bytes=old_bytes))
        page, directory, info = publication(base, IMAGE_HEADER.pack(*old))
        stream.seek(0)
        if (stream.read(PAGE) != page or values[3] != layout['bytes'] or
                values[3] != manifest['payload']['bytes']):
            raise ValueError('Native directory/header differs from its published manifest')
        stream.seek(0, 2)
        if stream.tell() != info['image_bytes']:
            raise ValueError('Native directory input is truncated or has an unknown tail')
        stream.seek(info['offset'])
        if stream.read(info['bytes']) != directory:
            raise ValueError('Native directory differs from its published geometry/catalogue')
        return header
    finally:
        stream.seek(position)


def publish_v3(source, output, catalog):
    """Publish a new model input from original banks, without recooking data.

    Only an explicit producer operation calls this. The source stays readonly,
    and no build invokes it implicitly or copies a model Image on each build.
    """
    from kernels.capture.image.native_image import HEADER as IMAGE_HEADER, apply_catalog, copy_input
    from kernels.capture.image.metadata import producer_commit
    source, output = Path(source), Path(output)
    manifest = apply_catalog(json.loads((source/'image.json').read_text()), catalog)
    payload = source/manifest['payload']['file']
    if payload.parent != source or payload.stat().st_size != manifest['payload']['bytes']:
        raise ValueError('Missing or changed native model input')
    with payload.open('rb') as stream:
        header = stream.read(IMAGE_HEADER.size)
    page, directory, info = publication(manifest, header)
    output.mkdir(parents=True, exist_ok=False)
    partial = output/'image.bin.next'
    with partial.open('wb') as stream:
        stream.write(page)
        copy_input(payload, stream, offset=4096, count=info['offset']-4096)
        stream.write(directory)
        stream.write(bytes(info['image_bytes']-stream.tell()))
    published = dict(manifest, producer_commit=producer_commit(),
        layout=dict(manifest['layout'], bytes=info['image_bytes']),
        payload=dict(file='image.bin', bytes=info['image_bytes']),
        runtime_descriptor=dict(format='modelos-native-descriptor-v1', offset=info['offset'],
            bytes=info['bytes'], source=str(source/'image.json'),
            boundary='Original weight/rotary/program bytes and offsets unchanged; directory publication only.'))
    partial.replace(output/'image.bin')
    metadata = output/'image.json.next'
    metadata.write_text(json.dumps(published, indent=2)+'\n')
    metadata.replace(output/'image.json')
    return published
