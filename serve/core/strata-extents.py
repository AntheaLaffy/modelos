#!/usr/bin/env python3
"""Compile read-only model-file extents into Image metadata, never copy weights."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess


def file_extents(stat, block):
    size = int(re.search(r'\bSize:\s*(\d+)', stat)[1])
    extents, end = [], 0
    for match in re.finditer(r'\((\d+)(?:-(\d+))?\):(\d+)(?:-(\d+))?', stat):
        lo, hi, physical, physical_end = match.groups()
        lo, hi, physical = int(lo), int(hi or lo), int(physical)
        assert physical_end is None or int(physical_end)-physical == hi-lo
        offset, length = lo*block, (hi-lo+1)*block
        assert offset >= end and offset < size
        if offset > end:
            extents.append(dict(offset=end, sector=(1<<64)-1, bytes=offset-end))
        length = min(length, size-offset)
        extents.append(dict(offset=offset, sector=physical*(block//512), bytes=length))
        end = offset+length
    if end < size:
        extents.append(dict(offset=end, sector=(1<<64)-1, bytes=size-end))
    assert size > 0 and extents and sum(e['bytes'] for e in extents) == size
    return dict(bytes=size, extents=extents)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--disk', type=Path, default=Path('/var/tmp/modelos-disk-tier/pack-9b70ad3f.raw'))
    p.add_argument('--out', type=Path, default=Path('/workspaces/build/core-strata/image-extents.json'))
    p.add_argument('--file', action='append', default=[])
    p.add_argument('--model-config', type=Path)
    a = p.parse_args()
    revision='9b70ad3f640b2546449bd05387407a64113acf8b'
    if a.model_config:
        assert a.model_config.resolve().is_relative_to('/workspaces/models/strata-resident')
        model=json.loads(a.model_config.read_text())
        assert a.disk.resolve()==Path('/var/tmp/modelos-disk-tier')/Path(model['disk']).name
        assert a.disk.with_name('READY').read_text().split()==[model['repo'],model['revision'],model['quant']]
        revision=model['revision']
        assert a.file, 'name the captured files; do not infer an IQ model layout'
    else:
        assert a.disk.resolve() == Path('/var/tmp/modelos-disk-tier/pack-9b70ad3f.raw')
    assert a.disk.with_name('READY').exists() and a.out.resolve().is_relative_to('/workspaces')
    state = Path('/workspaces/build/core-strata')
    env = dict(os.environ, LD_LIBRARY_PATH=str(state/'tools/usr/lib/x86_64-linux-gnu')+
               ':/workspaces/modelos/baselines/stock-root/usr/lib/x86_64-linux-gnu')
    debugfs = state/'tools/usr/sbin/debugfs'

    def query(command):
        return subprocess.check_output([str(debugfs), '-R', command, str(a.disk)],
                                       env=env, text=True, stderr=subprocess.DEVNULL)

    block = int(re.search(r'Block size:\s*(\d+)', query('stats'))[1])
    assert block == 4096
    files = a.file or ['/pack/experts.bin', '/ple-fp8.gguf', '/qwen-nvfp4-gptq-dense.gguf', '/token-embd-bf16.gguf']
    result = {}
    for name in files:
        assert re.fullmatch(r'/[A-Za-z0-9_./-]+', name) and '..' not in Path(name).parts
        result[name] = file_extents(query('stat '+name), block)
    a.out.write_text(json.dumps(dict(pack_revision=revision,
        disk=str(a.disk), block_bytes=block, files=result), indent=2)+'\n')
    print('STRATA_IMAGE_EXTENTS', len(result), 'files; metadata only', a.out)
