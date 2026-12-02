"""Publish a native model input as the one graph Image (MOSFLS01).

The input's bytes stay where they are, so every offset its native directory
names (tensors, programs) is still an offset into the Image. What changes is
the container: a source catalogue is appended to the payload, and the typed
directory after it declares the weights and the rotary tables as one data bank
each (one Payload span over the whole extent) and carries the native
directory, unchanged, as the Live part the model parses.
"""
import struct
import sys
from pathlib import Path

from kernels.capture.image import flash_descriptor
from kernels.capture.image.native_descriptor import FIELDS, HEADER as DESCRIPTOR, LOCATOR
from kernels.capture.image.native_image import HEADER, PAGE

CATALOGUE = struct.Struct('<8sIIQQQIIQQ64s')


def convert(source, output):
    source, output = Path(source), Path(output)
    if output.exists():
        raise ValueError('The graph Image is published once, to a new path')
    with source.open('rb') as stream:
        page = stream.read(PAGE)
        size = source.stat().st_size
        head = HEADER.unpack_from(page)
        magic, offset, count, version, _ = LOCATOR.unpack_from(page, HEADER.size)
        if head[:2] != (b'MOSNAT01', 3) or magic != b'MOSDESC1' or head[3] != size:
            raise ValueError('Not a published native model input')
        weights, rope = (head[4], head[5]), (head[6], head[7])
        stream.seek(offset)
        live = stream.read(count)
    d = dict(zip(FIELDS, DESCRIPTOR.unpack_from(live)[5:]))
    key = DESCRIPTOR.unpack_from(live)[4]
    name = live[d['name']:live.index(b'\0', d['name'])].decode()
    payload = size + 512
    catalogue = CATALOGUE.pack(b'MOSCAT02', 2, 128, 128, 0, 0, 0, 0, 128, 128, bytes(64))
    banks = [dict(bytes=b, first=i, count=1, alias=i, aliases=1, tier=1, keep_staging=False)
             for i, (_, b) in enumerate((weights, rope))]
    spans = [dict(offset=0, bytes=b, source=at, kind=1) for at, b in (weights, rope)]
    tail = flash_descriptor.encode(
        payload_bytes=payload, name=name, context=d['sequence'], vocab=d['vocab'],
        programs=None, controls=None, graphs=dict(templates=[]), key=key,
        data=dict(banks=banks, spans=spans, aliases=[dict(bank=i, va=0) for i in range(2)],
                  pack_bytes=weights[1] + rope[1], initialized_bytes=weights[1] + rope[1]),
        catalog=dict(offset=size, bytes=128), live=live)
    partial = output.with_name(output.name + '.next')
    with source.open('rb') as src, partial.open('wb') as out:
        while chunk := src.read(64 << 20):
            out.write(chunk)
        out.write(catalogue.ljust(512, b'\0'))
        out.write(tail)
    partial.replace(output)


if __name__ == '__main__':
    convert(*sys.argv[1:3])
