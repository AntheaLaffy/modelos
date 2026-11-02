#!/usr/bin/env python3
"""Existing L1 normalization with the witnessed DPS 320-thread geometry."""
import importlib.util
import json
from pathlib import Path
import sys

repo = Path(__file__).resolve().parents[2]
source = (repo / 'serve/gpu-l1/launch/image.py').read_text()
old = '==[256,1,1]'
assert source.count(old) == 1
source = source.replace(old, '==[320,1,1]')
exec(compile(source, str(repo / 'serve/gpu-l1/launch/image.py'), 'exec'),
     {'__name__': '__main__', '__file__': str(repo / 'serve/gpu-l1/launch/image.py')})
manifest = Path(sys.argv[4])
data = json.loads(manifest.read_text())
data['kind'] = 'captured CUDA Qwen DPS whole-request graph'
spec = importlib.util.spec_from_file_location('l1_image', repo / 'serve/gpu-l1/launch/image.py')
image = importlib.util.module_from_spec(spec)
spec.loader.exec_module(image)
sections = image.sections(Path(sys.argv[2]))
for node in data['nodes']:
    node['constant2'] = sections.get('.nv.constant2.' + node['entry'], b'').hex()
data['typed_fields'].append('immutable per-entry constant bank 2')
manifest.write_text(json.dumps(data, indent=2) + '\n')
