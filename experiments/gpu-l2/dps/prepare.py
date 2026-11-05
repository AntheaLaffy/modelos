#!/usr/bin/env python3
"""Freeze the already qualified optimized DPS inputs; never regenerate a trace.

The producer is ModelOS's megakernel lane. CUDA sources, cubin and headers are
copied without alteration. CPU reference and helper sources come from fixed
ModelOS commits. Preparation/building happens outside the ModelOS guest.
"""
import argparse
import hashlib
import importlib.util
import sys
import json
import shutil
import subprocess
from pathlib import Path

PROJECT = 'ac570cec6b884bf897366ed808d79fd8a2828c4c'
SMOKE_PROJECT = '5d306454ca2906e3ff6b3b1b084e657180d541ab'
CUBIN = 'ad2d7c716c0ba0996066528a4cd6df8fdc47948a69ef5527375d828f0360a321'
SOURCE = '5a79094d187cf8a1aa40cab4dd0ddd020a4ff2473ffb32f09a16ef184b76caaa'
WEIGHTS = '191b151da365da620a5e553dcf2ec8ea87bcd9e7af9c02505ec69cfd4cffbef0'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--engine', type=Path, default=Path('/workspaces/megakernel/dps-optimized-native'))
    p.add_argument('--weights', type=Path, default=Path('/workspaces/megakernel/qwen3-fp16.bin'))
    p.add_argument('--out', type=Path, default=Path('/workspaces/l2/dps'))
    a = p.parse_args()
    repo = Path(__file__).resolve().parents[3]
    inputs = a.out / 'inputs'
    inputs.mkdir(parents=True, exist_ok=True)
    compiler = json.loads((a.engine / 'compiler.json').read_text())
    assert compiler['source_sha256'] == sha(a.engine / 'parallel.cu') == SOURCE
    assert compiler['cubin_sha256'] == sha(a.engine / 'parallel.cubin') == CUBIN
    assert a.weights.stat().st_size == 1192235008 and sha(a.weights) == WEIGHTS

    def freeze(source, target):
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            assert sha(source) == sha(target), f'existing frozen input differs: {target}'
        else:
            shutil.copyfile(source, target)
        assert sha(source) == sha(target)

    engine_files = ('graph.json', 'compiler.json', 'parallel.cu', 'parallel.cubin',
                    'dps_arch.cuh', 'dps_scheduler.cuh', 'qwen-gpu.h')
    for name in engine_files:
        freeze(a.engine / name, inputs / name)
    freeze(a.weights, a.out / 'qwen3-fp16.bin')
    assert json.loads((inputs / 'graph.json').read_text())['cubin_sha256'] == CUBIN

    helpers = {
        'image.py': 'serve/gpu-l1/image.py',
        'decode.py': 'serve/gpu-l1/decode.py',
        'normalize.py': 'serve/gpu-l1/normalize.py',
        'launch-image.py': 'serve/gpu-l1/launch/image.py',
        'reference.json': 'docs/minimal-serve/reference.json',
        'reference-128.json': 'docs/gpu-serve/l1-parallel-128-reference.json',
        'engine-artifacts.json': 'docs/megakernel/optimization/native/artifacts.json',
    }
    for name, path in helpers.items():
        content = subprocess.check_output(['git', '-C', str(repo), 'show', PROJECT + ':' + path])
        target = inputs / name
        if target.exists():
            assert target.read_bytes() == content, target
        else:
            target.write_bytes(content)
    sys.path.insert(0, str(inputs))
    spec = importlib.util.spec_from_file_location('l2_engine_elf', inputs / 'launch-image.py')
    elf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(elf)
    sections = elf.sections(inputs / 'parallel.cubin')
    section_proof = []
    for node in json.loads((inputs / 'graph.json').read_text())['nodes']:
        code, constant2 = bytes.fromhex(node['code']), bytes.fromhex(node['constant2'])
        assert code == sections['.text.' + node['entry']]
        assert constant2 == sections['.nv.constant2.' + node['entry']]
        section_proof.append(dict(entry=node['entry'], code_bytes=len(code),
                                 code_sha256=hashlib.sha256(code).hexdigest(),
                                 constant2_bytes=len(constant2),
                                 constant2_sha256=hashlib.sha256(constant2).hexdigest()))
    smoke = inputs / 'smoke'
    smoke.mkdir(exist_ok=True)
    for name, path in {
        'image.py': 'serve/gpu-l1/image.py',
        'decode.py': 'serve/gpu-l1/decode.py',
        'normalize.py': 'serve/gpu-l1/normalize.py',
        'workload.json': 'serve/gpu-l1/workload-image.json',
    }.items():
        content = subprocess.check_output(['git', '-C', str(repo), 'show', SMOKE_PROJECT + ':' + path])
        target = smoke / name
        if target.exists():
            assert target.read_bytes() == content, target
        else:
            target.write_bytes(content)
    required = list(engine_files) + list(helpers) + ['smoke/' + x for x in ('image.py', 'decode.py', 'normalize.py', 'workload.json')]
    manifest = dict(
        format='modelos-l2-dps-inputs', version=1, project=PROJECT,
        smoke_project=SMOKE_PROJECT, engine_cubin_sha256=CUBIN,
        engine_source_sha256=SOURCE, weights_sha256=WEIGHTS, weights_bytes=1192235008,
        input_files={name: sha(inputs / name) for name in sorted(required)},
        engine='Qwen DPS optimized FP16 B1; 170 CTAs, 320 threads; unmodified producer cubin',
        numerical_gate='Five 64-output prompts and one 128/128 case, four repeats, 1792 token comparisons',
        producer=str(a.engine), weights_source=str(a.weights), engine_section_proof=section_proof,
        provenance='Existing producer artifacts copied with hashes. No stock trace or removed raw directory regenerated.')
    (inputs / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('L2_DPS_INPUTS_FROZEN', CUBIN, WEIGHTS)


if __name__ == '__main__':
    main()
