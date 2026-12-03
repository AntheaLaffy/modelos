#!/usr/bin/env python3
"""Bounded copies of suite/job evidence; runner originals are never changed."""
import io
import json
import os
from pathlib import Path
import sys
import tarfile


def bundle(work, destination, limit=256 << 20, per_file=8 << 20):
    candidates, absent, errors = set(), set(), []

    def tree(root):
        if not root.is_dir():
            absent.add(str(root))
            return
        for directory, dirs, files in os.walk(root):
            # Input snapshots and captured device memory are not job logs.
            dirs[:] = [d for d in dirs if d not in ('storage', 'artifacts', 'build', 'init-root')]
            for name in files:
                path = Path(directory)/name
                if path.suffix in ('.json', '.jsonl', '.log', '.txt', '.out', '.err', '.stderr', '.stdout') or name in ('stdout', 'stderr', 'console', 'serial'):
                    candidates.add(path)

    tree(work)
    report = work/'suite/suite.json'
    if report.is_file():
        def visit(value, key=''):
            if isinstance(value, dict):
                for name, child in value.items():
                    visit(child, name)
            elif isinstance(value, list):
                for child in value:
                    visit(child, key)
            elif isinstance(value, str):
                if key == 'job' or key.endswith('_sources'):
                    tree(Path(value))
                elif key == 'missing_outputs':
                    filename = next((piece for piece in value.split(': ') if piece.startswith('/')), None)
                    if filename:
                        path = Path(filename)
                        if path.is_file():
                            candidates.add(path)
                        else:
                            absent.add(str(path))
        try:
            visit(json.loads(report.read_text()))
        except (OSError, ValueError) as error:
            errors.append(f'{report}: {error}')
    # A submit/receipt exception can leave a job with only the suite's log.
    jobs = Path('/workspaces/modelos/jobs')
    for log in (work/'suite').glob('bench-*.log'):
        tree(jobs/log.stem)
    index, used = [], 0
    per_file = min(per_file, limit//max(1, len(candidates)))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(destination, 'w:gz') as archive:
        for path in sorted(candidates, key=lambda p: (p.suffix not in ('.log', '.stderr', '.stdout'), str(p))):
            row = dict(source=str(path), segments=[])
            index.append(row)
            try:
                size = path.stat().st_size
                row['bytes'] = size
                count = min(size, per_file, max(0, limit-used))
                ranges = [(0, count)] if count == size else [(0, count//2), (size-count+count//2, count-count//2)]
                with path.open('rb') as source:
                    for offset, length in ranges:
                        if not length and size:
                            continue
                        source.seek(offset)
                        data = source.read(length)
                        name = str(path).lstrip('/')
                        if count != size:
                            name += f'.bytes-{offset}-{offset+len(data)}'
                        info = tarfile.TarInfo(name)
                        info.size = len(data)
                        archive.addfile(info, io.BytesIO(data))
                        row['segments'].append(dict(member=name, offset=offset, bytes=len(data)))
                        used += len(data)
                row['complete'] = count == size
            except OSError as error:
                row['error'] = str(error)
        manifest = dict(files=index, absent=sorted(absent), errors=errors, copied_bytes=used,
                        limit_bytes=limit, per_file_bytes=per_file,
                        originals='Retained on the runner at each source path')
        data = (json.dumps(manifest, indent=1)+'\n').encode()
        info = tarfile.TarInfo('manifest.json')
        info.size = len(data)
        archive.addfile(info, io.BytesIO(data))
    return manifest


if __name__ == '__main__':
    bundle(Path(sys.argv[1]), Path(sys.argv[2]))
