"""Stream the original checkpoint packer into a byte comparator.

No model Image or packed weight copy is created. Explicit source paths may
relocate retained checkpoints whose old packaging caches were retired.
"""
from contextlib import ExitStack
from pathlib import Path
import struct
from models.qwen3.producer import layout, copy_ranges
from kernels.capture.image.metadata import read_json
from kernels.capture.image.native_image import PAGE


class Compare:
    def __init__(self, stream):
        self.stream = stream
        self.bytes = 0

    def write(self, data):
        at = self.stream.tell()
        if self.stream.read(len(data)) != data:
            raise ValueError(f'Rebuilt input bytes differ at Image offset {at}')
        self.bytes += len(data)
        return len(data)


def check(model, disk, checkpoint, *, compare=True):
    checkpoint = Path(checkpoint)
    if checkpoint.suffix == '.json':
        index = read_json(checkpoint.read_bytes())
        names = sorted(set(index['weight_map'].values()))
        if any(Path(name).name != name for name in names):
            raise ValueError('Checkpoint shard must be a local file name')
        files = [checkpoint.parent/name for name in names]
    else:
        files = [checkpoint]
    with ExitStack() as held:
        tensors, sources, virtual = {}, {}, 0
        for path in files:
            source = held.enter_context(path.open('rb'))
            raw = source.read(8)
            if len(raw) != 8:
                raise ValueError('Truncated checkpoint header: '+str(path))
            count, = struct.unpack('<Q', raw)
            size = path.stat().st_size-8-count
            if not 0 < count or size < 0:
                raise ValueError('Invalid checkpoint header length')
            header = read_json(source.read(count))
            header.pop('__metadata__', None)
            for name, row in header.items():
                if name in tensors:
                    raise ValueError('Duplicate checkpoint tensor: '+name)
                lo, hi = row['data_offsets']
                if not 0 <= lo < hi <= size:
                    raise ValueError('Tensor exceeds checkpoint shard: '+name)
                tensors[name] = dict(row, data_offsets=[virtual+lo, virtual+hi])
                sources[name] = (source, 8+count, virtual)
            virtual += size
        objects, extent = layout(model['configuration'], tensors, virtual)
        original = {row['name']:row for row in model['layout']['tensors']
                    if row['name'] != 'rotary.cos_sin'}
        if set(original) != set(objects) or extent != model['layout']['weights_bytes']:
            raise ValueError('Rebuilt checkpoint object set/extent differs from Image')
        stream = held.enter_context(Path(disk).open('rb'))
        output = Compare(stream)
        previous, tensor_bytes, padding_bytes = PAGE, 0, 0
        for name, obj in objects.items():
            if 'alias_of' in obj:
                if original[name] != dict(original[obj['alias_of']], name=name):
                    raise ValueError('Rebuilt tied head differs from Image')
                continue
            row = original[name]
            if (row['offset'] != PAGE+obj['offset'] or row['bytes'] != obj['bytes']
                    or row['shape'] != obj['shape'] or row['dtype'] != obj['dtype']):
                raise ValueError('Rebuilt checkpoint object differs from Image: '+name)
            if compare:
                stream.seek(previous)
                gap = row['offset']-previous
                output.write(bytes(gap))
                padding_bytes += gap
                for chunk in obj['sources']:
                    source, base, origin = sources[chunk['name']]
                    copy_ranges(source, output, base, [dict(chunk, offset=chunk['offset']-origin)])
                    tensor_bytes += chunk['bytes']
                previous = row['offset']+row['bytes']
        return dict(checkpoint=str(checkpoint), shards=len(files), tensors=len(objects),
                    compared_bytes=output.bytes, compared_tensor_bytes=tensor_bytes,
                    compared_padding_bytes=padding_bytes, source_layout_rebuilt=True,
                    all_tensor_bytes_equal=compare,
                    boundary='Original checkpoint packer and exact source tensor bytes; no new Image, GPU or numerical inference')
