#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Strict original Flash CPU routing cohort; host control, never guest parity."""
import argparse
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.paths import paths, build_locks


def commands(manifest, output, workers=0):
    binary = paths['build'] / 'tests/flash-cpu-layer/check'
    result = []
    for case in manifest['cases']:
        directory = Path(case['directory'])
        # Read original metadata before spending time compiling anything.
        for name in ('input.bin', 'ids.bin', 'weights.bin', 'reference.bin'):
            if not (directory / name).is_file():
                raise FileNotFoundError(directory / name)
        blobs = []
        for blob in case['blobs']:
            path = directory / blob['path']
            if not path.is_file():
                raise FileNotFoundError(path)
            blobs.append(str(blob['expert']) + '=' + str(path))
        result.append([str(binary), *(['--workers', str(workers)] if workers else []), str(directory), str(output / directory.name),
            *[str(case[key]) for key in ('input_width', 'hidden_width', 'gate_up_type',
                'down_type', 'tokens', 'top_k', 'experts')],
            ','.join(map(str, case['cpu_rows'])),
            str(paths['build'] / 'model-disks/flash-parts.raw'), str(case['layer']), *blobs])
    return result


def child_limit():
    resource.setrlimit(resource.RLIMIT_AS, (8 << 30, 8 << 30))


def run(command, log, timeout):
    return subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
        timeout=timeout, preexec_fn=child_limit, env=os.environ.copy())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=0, help='host thread control using typed AP assignments')
    parser.add_argument('--build', action='store_true', help='replace the canonical CPU production object')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    manifest = json.loads(args.inputs.read_text())
    cohort = commands(manifest, args.output, args.workers)
    if args.dry_run:
        print(json.dumps({'build': args.build, 'commands': cohort,
            'child_address_space_bytes': 8 << 30, 'case_timeout_seconds': 60}, indent=2))
        return 0
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    results = []
    code = 1
    try:
        (args.output / 'commands.json').write_text(json.dumps(cohort, indent=2) + '\n')
        # Never acquire EX while already retaining SH.
        with build_locks(paths['build'], exclusive=args.build):
            if args.build:
                with (args.output / 'build.log').open('w') as log:
                    run(['python3', 'kernels/capture/cpu.py'], log, 480).check_returncode()
                    # Refresh both canonical root rlibs used by this original
                    # host control; a dependency build alone leaves core's root
                    # rlib stale even though Cargo updated its hashed dependency.
                    for manifest in ['os/Cargo.toml','models/Cargo.toml']:
                        run(['cargo', 'build', '--offline', '--manifest-path', manifest, '--lib'], log, 180).check_returncode()
                    binary = Path(cohort[0][0])
                    binary.parent.mkdir(parents=True, exist_ok=True)
                    run(['rustc', '--edition=2021', '-Copt-level=2', '-Crelocation-model=static',
                        '-Clink-arg=-no-pie', '--extern',
                        'modelos_core=' + str(paths['build'] / 'cargo/debug/libmodelos_core.rlib'),
                        '--extern', 'modelos_models=' + str(paths['build'] / 'cargo/debug/libmodelos_models.rlib'),
                        '-Ldependency=' + str(paths['build'] / 'cargo/debug/deps'),
                        '-Clink-arg=' + str(paths['build'] / 'offload/cpu-production/production.o'),
                        'tests/flash_cpu_layer.rs', '-o', str(binary)], log, 180).check_returncode()
            for command in cohort:
                destination = Path(command[4 if args.workers else 2])
                destination.mkdir()
                with (destination / 'run.log').open('w') as log:
                    completed = run(command, log, 60)
                receipt = json.loads((destination / 'result.json').read_text()) if (destination / 'result.json').exists() else {}
                results.append({'directory': str(destination), 'returncode': completed.returncode, **receipt})
        code = 0 if results and all(row['returncode'] == 0 for row in results) else 1
    finally:
        summary = {'cases': results, 'returncode': code,
            'seconds': time.monotonic() - started, 'child_address_space_bytes': 8 << 30,
            'boundary': 'Host original final-layer CPU pair outputs through Layer, owner CpuQueue and ProductionKernels; excludes router arithmetic, GPU combine, model inference, guest and performance qualification'}
        (args.output / 'result.json').write_text(json.dumps(summary, indent=2) + '\n')
        (args.output / 'done.json').write_text(json.dumps({'returncode': code}) + '\n')
        (args.output / 'exit').write_text(str(code))
    return code


if __name__ == '__main__':
    sys.exit(main())
