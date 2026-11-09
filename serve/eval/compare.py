"""Build/run two perf configurations or compare retained job receipts."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics
import subprocess
import time

from serve.eval.counters import decode
from tools.paths import paths

ROOT = Path(__file__).resolve().parents[2]


def selected(shape, batch, filters):
    for item in filters:
        requested, _, batches = item.partition(':')
        if requested == shape and (not batches or batch in [int(b.lstrip('Bb')) for b in batches.split(',')]):
            return True
    return not filters


def read_job(path, filters):
    path = Path(path)
    folder = path if path.is_dir() else path.parent
    source = folder / 'client-done.json'
    data = json.loads(source.read_text())
    groups = defaultdict(list)
    for row in data.get('closed_loops', []):
        shape = f'{row["input_tokens"]}/{row["output_tokens"]}'
        if selected(shape, row['batch'], filters):
            groups[shape, row['batch'], row.get('gpu_path')].append(row)
    closed = []
    for (shape, batch, gpu_path), samples in groups.items():
        complete = [r['latency_s'] * 1000 for r in samples if r.get('complete_streams') == batch]
        closed.append(dict(shape=shape, batch=batch, gpu_path=gpu_path,
                           offered_streams=sum(r['batch'] for r in samples),
                           complete_streams=sum(r.get('complete_streams', 0) for r in samples),
                           exact_streams=sum(r.get('exact_streams', 0) for r in samples),
                           latency_ms_samples=[r['latency_s'] * 1000 for r in samples],
                           complete_latency_ms_samples=complete,
                           median_ms=statistics.median(complete) if complete else None,
                           min_ms=min(complete) if complete else None,
                           max_ms=max(complete) if complete else None))
    profiles = [dict(shape=r.get('shape', '128/128'), batch=r['batch'],
                     gpu_path=r.get('gpu_path'), counters=decode(r['stats']))
                for r in data.get('component_profiles', [])
                if selected(r.get('shape', '128/128'), r['batch'], filters)]
    return dict(source=str(source), execution_completed=data.get('execution_completed'),
                pass_=data.get('pass_'), closed=closed, profiles=profiles,
                open_loops=data.get('open_loops', []))


def pair(left, right):
    """A multi-path job retains each series; ambiguous deltas remain null."""
    groups = defaultdict(lambda: dict(a=[], b=[]))
    for side, data in [('a', left), ('b', right)]:
        for row in data['closed']:
            groups[row['shape'], row['batch']][side].append(row)
    rows = []
    for (shape, batch), sides in groups.items():
        a, b = sides['a'], sides['b']
        delta = regression = None
        if len(a) == len(b) == 1 and a[0]['median_ms'] and b[0]['median_ms'] is not None:
            delta = (b[0]['median_ms'] / a[0]['median_ms'] - 1) * 100
            regression = delta > 3 and b[0]['min_ms'] > a[0]['max_ms']
        rows.append(dict(shape=shape, batch=batch, **sides,
                         b_vs_a_percent=delta, regression=regression))
    return rows


def markdown(report):
    lines = ['| Shape | A ms median[min,max] | B ms median[min,max] | B/A change |',
             '|---|---|---|---|']
    def cell(series):
        return '; '.join((f'{r["gpu_path"] or "engine"}: ' +
                         (f'{r["median_ms"]:.3f}[{r["min_ms"]:.3f},{r["max_ms"]:.3f}]'
                          if r['median_ms'] is not None else 'incomplete')) for r in series) or 'unmeasured'
    for row in report['rows']:
        change = row['b_vs_a_percent']
        lines.append(f'| {row["shape"]} B{row["batch"]} | {cell(row["a"])} | {cell(row["b"])} | ' +
                     (f'{change:+.2f}%' if change is not None else 'unavailable') + ' |')
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compare', nargs=2, required=True, metavar=('A', 'B'),
                        help='Perf manifest JSON files, completed job directories, or captured/native with --config')
    parser.add_argument('--config', type=Path, help='Common manifest for captured/native selectors')
    parser.add_argument('--shapes', nargs='+', default=[], help='128/128:B1,B64 or 512/1')
    parser.add_argument('--build', type=Path, help='Current build directory, replaced for fresh runs')
    parser.add_argument('--output', type=Path, required=True, help='Pair receipts and table directory')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    configs, jobs = {}, {}
    for side, name in zip(('a', 'b'), args.compare):
        path = Path(name)
        if path.is_dir() or (path.is_file() and path.name in ('done.json', 'client-done.json')):
            jobs[side] = path
            continue
        config = json.loads((args.config if name in ('captured', 'native') else path).read_text())
        if name in ('captured', 'native'):
            config['gpu_paths'] = [name]
        if args.shapes:
            shapes = config.get('closed_shapes',
                [('128/128', b) for b in (1, 4, 16, 32, 64)] +
                [(s, 1) for s in ('64/1', '512/1', '1024/1')] + [('2048/128', b) for b in (1, 16)])
            config['closed_shapes'] = [r for r in shapes if selected(r[0], r[1], args.shapes)]
            config['open_shapes'] = []
            if 'component_shapes' in config:
                config['component_shapes'] = [r for r in config['component_shapes']
                                              if selected(r[0], r[1], args.shapes)]
        configs[side] = config
    report = dict(inputs=args.compare, diagnostic=True, rows=[], build=None,
                  boundary='Complete text HTTP/SSE request latency; expected output counts; mismatch report-only; retain each sample and path. Counters overlap, not an additive partition.')
    if configs:
        build = args.build or paths['build']
        if any(config['engine'] == 'modelos' for config in configs.values()):
            command = [str(ROOT / 'modelos'), 'build', '--out', str(build)]
            with (args.output / 'build.log').open('w') as log:
                code = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
            report['build'] = dict(command=command, returncode=code, directory=str(build))
            if code:
                report['error'] = f'Build failed: see {args.output / "build.log"}'
                (args.output / 'pair.json').write_text(json.dumps(report, indent=2) + '\n')
                print(report['error'])
                return code
        for side, config in configs.items():
            path = args.output / f'{side}-config.json'
            path.write_text(json.dumps(config, indent=2) + '\n')
            job = paths['jobs'] / f'perf-pair-{time.time_ns()}-{side}'
            command = [str(ROOT / 'modelos'), 'test', 'perf', '--build', str(build),
                       '--config', str(path), '--output', str(job), '--wait']
            with (args.output / f'{side}.log').open('w') as log:
                code = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
            report[side + '_run'] = dict(command=command, returncode=code)
            jobs[side] = job
    for side in ('a', 'b'):
        try:
            report[side] = read_job(jobs[side], args.shapes)
        except (OSError, ValueError) as error:
            report[side] = dict(error=str(error), closed=[], profiles=[])
    report['rows'] = pair(report['a'], report['b'])
    report['execution_completed'] = all('error' not in report[s] for s in ('a', 'b'))
    (args.output / 'pair.json').write_text(json.dumps(report, indent=2) + '\n')
    table = markdown(report)
    (args.output / 'pair.md').write_text(table)
    print(table, end='')
    for side in ('a', 'b'):
        if 'error' in report[side]:
            print(f'{side}: {report[side]["error"]}')
    return 0 if report['execution_completed'] else 1


if __name__ == "__main__":
    raise SystemExit(main())
