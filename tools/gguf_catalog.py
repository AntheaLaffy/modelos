#!/usr/bin/env python3
"""Write catalog.bin and catalog.json for the GGUF files of an ext4 source pack."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def build(pack, paths, capacity):
    """Compile the catalogue of GGUF files read through pack (an Ext4 or equivalent).

    Each file is one source blob named source/PATH; each tensor is a typed
    slice named tensor/NAME, the names weights.prepare and tier look up."""
    from kernels.capture.image.catalog import compile_catalog, gguf_objects
    from models.flash.weights import metadata
    files, objects = {}, []
    for path in paths:
        size, extents = pack.layout(path)
        files[path] = dict(bytes=size, extents=[dict(offset=o, sector=s, bytes=n) for o, s, n in extents])
        rows = []
        metadata(pack, path, rows)
        rows.sort(key=lambda row: row['file_offset'])
        for row, after in zip(rows, rows[1:] + [dict(file_offset=size)]):
            row['padded_bytes'] = after['file_offset'] - row['file_offset']
        objects.append(dict(name='source/' + path, file=path, offset=0, bytes=size, kind=2))
        objects += gguf_objects(dict(version=3, data_offset=rows[0]['file_offset'], tensors=rows), path)
    return compile_catalog(files, objects, capacity)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pack', required=True, help='ext4 disk holding the GGUF files')
    parser.add_argument('--gguf', required=True, action='append', help='GGUF paths inside the disk, in shard order')
    parser.add_argument('--output', required=True, help='new directory for catalog.bin and catalog.json')
    args = parser.parse_args(argv)
    from kernels.capture.image.ext4 import Ext4
    pack = Ext4(args.pack)
    catalog, names = build(pack, args.gguf, Path(args.pack).stat().st_size)
    output = Path(args.output)
    output.mkdir(parents=True)
    (output / 'catalog.bin').write_bytes(catalog)
    (output / 'catalog.json').write_text(json.dumps(names))
    print(json.dumps(dict(output=str(output), sources=len(names['sources']), objects=len(names['objects']),
                          logical_bytes=names['logical_bytes'])))


if __name__ == '__main__':
    main()
