#!/usr/bin/env python3
"""Extend the existing checked L1 header with immutable compiler constant bank 2."""
import importlib.util
import json
from pathlib import Path
import sys

repo = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('l1_image', repo / 'serve/gpu-l1/launch/image.py')
image = importlib.util.module_from_spec(spec)
spec.loader.exec_module(image)
manifest, output = map(Path, sys.argv[1:])
data = json.loads(manifest.read_text())
image.from_manifest(manifest, output)
source = output.read_text()
arrays = []
for i, node in enumerate(data['nodes']):
    blob = bytes.fromhex(node['constant2'])
    assert 0 < len(blob) <= 1024
    arrays.append(f'static const unsigned char graph_c2_{i}[]={{' + ','.join(map(str, blob)) + '};')
    marker = '{.name="' + node['entry'] + '",'
    assert source.count(marker) == 1
    source = source.replace(marker, marker + f'.constant2=graph_c2_{i},.constant2_bytes=sizeof(graph_c2_{i}),')
output.write_text('#define L1_LAUNCH_IS_DPS 1\n' + '\n'.join(arrays) + '\n' + source)
