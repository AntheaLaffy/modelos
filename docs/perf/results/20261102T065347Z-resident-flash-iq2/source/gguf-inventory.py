#!/usr/bin/env python3
"""Read GGUF headers without reading tensor data; byte counts include padding."""
import argparse
from collections import Counter
import json
from pathlib import Path
import struct

parser = argparse.ArgumentParser()
parser.add_argument('file', type=Path)
parser.add_argument('--file-bytes', type=int, help='Full size when input is an HTTP-range header')
parser.add_argument('--out', type=Path, required=True)
args = parser.parse_args()
with args.file.open('rb') as stream:
    def read(fmt):
        values = struct.unpack('<' + fmt, stream.read(struct.calcsize('<' + fmt)))
        return values[0] if len(values) == 1 else values

    def string():
        return stream.read(read('Q')).decode('utf-8', errors='replace')

    def value(kind):
        if kind == 8:
            return string()
        if kind == 9:
            element, count = read('I'), read('Q')
            return [value(element) for _ in range(count)]
        return read({0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i',
                     6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}[kind])

    assert stream.read(4) == b'GGUF'
    version, count, metadata_count = read('I'), read('Q'), read('Q')
    metadata = {}
    for _ in range(metadata_count):
        key = string()
        metadata[key] = value(read('I'))
    rows = []
    for _ in range(count):
        name = string()
        dimensions = [read('Q') for _ in range(read('I'))]
        rows.append(dict(name=name, dims=dimensions, type=read('I'), offset=read('Q')))
    alignment = metadata.get('general.alignment', 32)
    start = (stream.tell() + alignment - 1) // alignment * alignment
size = args.file_bytes or args.file.stat().st_size
totals = Counter()
for index, row in enumerate(rows):
    row['file_offset'] = start + row['offset']
    row['padded_bytes'] = (rows[index + 1]['offset'] if index + 1 < len(rows) else size - start) - row['offset']
    row['category'] = 'experts' if '_exps.' in row['name'] else 'ple' if 'per_layer_token_embd' in row['name'] else 'main-other'
    totals[row['category']] += row['padded_bytes']
args.out.write_text(json.dumps(dict(file=str(args.file), file_bytes=size, version=version,
     data_offset=start, tensors=rows, totals=totals,
     meta={k: v for k, v in metadata.items() if not k.startswith('tokenizer.')}), indent=2) + '\n')
print(json.dumps(dict(file=str(args.file), totals=totals, tensors=len(rows))))
