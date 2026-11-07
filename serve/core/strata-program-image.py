#!/usr/bin/env python3
"""Materialize actual Flash-Next program objects without weight-bank shadows.

Keep whole linked program allocations and every original GPU alias. This is
an Image input, not a proof of transitive data/parameter binding or inference.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def prepare(run, disk, output):
    run, disk, output = Path(run), Path(disk), Path(output)
    if output.exists():
        raise ValueError("Program Image output already exists: " + str(output))
    if not output.is_absolute() or not output.resolve().is_relative_to('/workspaces') or output.resolve().is_relative_to(ROOT):
        raise ValueError("Program Image outputs belong outside the source tree under /workspaces")
    sys.path.insert(0, str(ROOT / 'serve/gpu-l1'))
    reader = module('strata_program_reader', ROOT / 'serve/core/strata-image-reader.py')
    contract = module('strata_program_contract', ROOT / 'serve/core/strata-qmd-contract.py')
    packets = module('strata_program_packets', ROOT / 'serve/kernels/image-stream.py')
    decoder = module('strata_program_decoder', ROOT / 'serve/gpu-l1/normalize.py')
    banks, entries = {}, set()
    output.mkdir(parents=True)
    payload = output / 'programs.bin'
    # The incomplete marker remains if admission fails; consumers require image.json.
    with payload.open('wb') as data:
        for template, filename in [('decode', 'strata-stream.json'), ('prefill', 'strata-stream-prefill.json')]:
            stream = json.loads((run / 'capture' / filename).read_text())
            with reader.ImageReader(run, stream['before'], disk=disk) as pre, reader.ImageReader(run, stream['after'], disk=disk) as post:
                seen, _, _ = contract.admit(stream, pre, post, packets, decoder)
                used = set()
                for _, qmd in seen:
                    value = int.from_bytes(qmd, 'little')
                    bits = lambda hi, lo: (value >> lo) & ((1 << (hi-lo+1))-1)
                    program = (bits(1055,1024) | (bits(1076,1056)<<32)) << 4
                    if not program:
                        continue
                    allocation, offset = pre.gpu_binding(program, 128)
                    entries.add((allocation, offset, program))
                    used.add(allocation)
                for allocation in sorted(used):
                    item = pre.plan['allocations'][allocation]
                    size = item['size']
                    # Program references must identify small dedicated code banks,
                    # never the huge routed expert cache or a host cold bank.
                    if size <= 0 or size > 32 << 20 or size & 4095:
                        raise ValueError('Program entry is not in a bounded dedicated bank')
                    aliases = [dict(va=m['va'], bytes=m['bytes'], offset=m['offset'])
                               for m in pre.plan['mappings'] if m['allocation']==allocation]
                    if not aliases or any(a['va']<=0 or a['bytes']<=0 or a['offset']<0 or
                        (a['va']|a['bytes']|a['offset']) & 4095 or
                        a['va']+a['bytes']>1<<47 or a['offset']+a['bytes']>size for a in aliases):
                        raise ValueError('Invalid program-bank aliases')
                    fresh = allocation not in banks
                    start = data.tell() if fresh else banks[allocation]['source_offset']
                    if not fresh and (banks[allocation]['bytes'] != size or banks[allocation]['aliases'] != aliases):
                        raise ValueError('Program geometry changes between templates')
                    for at in range(0,size,65536):
                        n = min(65536,size-at)
                        block = pre.read(allocation,at,n)
                        if block != post.read(allocation,at,n):
                            raise ValueError('Mutable bytes in a proposed program bank')
                        if fresh:
                            data.write(block)
                        else:
                            # Compare in bounded chunks against the first template.
                            with payload.open('rb') as prior:
                                data.flush(); prior.seek(start+at)
                                if prior.read(n) != block:
                                    raise ValueError('Program bytes differ between templates')
                    if fresh:
                        banks[allocation] = dict(allocation=allocation, kind='program', bytes=size,
                            source_offset=start, aliases=aliases, checked_templates=[template])
                    else:
                        banks[allocation]['checked_templates'].append(template)
    # A single resident program Image must also preserve banks not referenced
    # by one template: do not combine incompatible prefill/decode versions.
    with payload.open('rb') as stored:
        for template, filename in [('decode','strata-stream.json'),('prefill','strata-stream-prefill.json')]:
            stream=json.loads((run/'capture'/filename).read_text())
            with reader.ImageReader(run,stream['before'],disk=disk) as pre, reader.ImageReader(run,stream['after'],disk=disk) as post:
                for allocation, bank in sorted(banks.items()):
                    if template in bank['checked_templates']:
                        continue
                    for at in range(0,bank['bytes'],65536):
                        n=min(65536,bank['bytes']-at)
                        stored.seek(bank['source_offset']+at)
                        block=stored.read(n)
                        if block!=pre.read(allocation,at,n) or block!=post.read(allocation,at,n):
                            raise ValueError('A program bank needs per-template versions')
                    bank['checked_templates'].append(template)
                for bank in banks.values():
                    bank['checked_templates'].sort()
    commit = subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()
    manifest = dict(format='modelos-strata-program-objects-v1', model='Qwen3.8-Flash-Next IQ3_S',
        producer_commit=commit, source_run=str(run), source_pack=str(disk.resolve(strict=True)),
        payload='programs.bin', payload_bytes=payload.stat().st_size,
        objects=[banks[k] for k in sorted(banks)],
        entries=[dict(allocation=a,offset=o,va=v) for a,o,v in sorted(entries)],
        boundary='Actual retained whole linked program banks and aliases, equal before/after both source templates; no GPU mapping/launch, mutable data/callee closure or full model forward proof')
    (output/'image.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--disk',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    m=prepare(a.run,a.disk,a.out)
    print(json.dumps(dict(objects=len(m['objects']),entries=len(m['entries']),bytes=m['payload_bytes'],boundary=m['boundary'])))
