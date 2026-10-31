#!/usr/bin/env python3
"""Measure selected build objects; these are pre-link sizes, not resident RSS."""
import csv
import os
from pathlib import Path
import re
import subprocess
import sys
from collections import defaultdict

profile = sys.argv[1] if len(sys.argv) > 1 else 'modelos'
src = Path(os.environ.get('LINUX_SRC', '/workspaces/src/linux')).resolve()
out = Path(os.environ.get('BUILD_ROOT', '/workspaces/build')) / profile
totals = defaultdict(lambda: [0, 0, 0, 0, set()])
seen = set()
archives = [p for p in out.glob('*/built-in.a')]
archives += [p for p in out.glob('arch/*/built-in.a')]
archives += [p for p in out.glob('lib/lib.a')]
archives += [p for p in out.glob('arch/*/lib/lib.a')]
for archive in sorted(archives):
    members = subprocess.check_output(['ar', 't', str(archive)], text=True).splitlines()
    for name in members:
        obj = Path(name)
        if not obj.is_absolute():
            obj = archive.parent / obj
        obj = obj.resolve()
        if obj in seen:
            continue
        seen.add(obj)
        relative = obj.relative_to(out.resolve())
        group = '/'.join(relative.parts[:2]) if relative.parts[0] == 'arch' else relative.parts[0]
        if archive.name == 'lib.a':
            group = str(archive.relative_to(out))
        row = totals[group]
        result = subprocess.check_output(['size', '-B', str(obj)], text=True).splitlines()
        fields = result[-1].split()
        row[0] += 1
        for i in range(3):
            row[i + 1] += int(fields[i])
        cmd = obj.with_name('.' + obj.name + '.cmd')
        if cmd.exists():
            match = re.search(r'^source_.*?\s*:=\s*(.+)$', cmd.read_text(), re.M)
            if match:
                source = Path(match.group(1))
                if not source.is_absolute():
                    source = src / source
                if source.exists() and source.suffix in ('.c', '.S', '.rs') and source.is_relative_to(src):
                    row[4].add(source)
writer = csv.writer(sys.stdout, delimiter='\t', lineterminator='\n')
writer.writerow(['subsystem', 'objects', 'text', 'data', 'bss', 'unique_sources', 'source_lines'])
for group, (objects, text, data, bss, sources) in sorted(totals.items()):
    lines = sum(len(p.read_bytes().splitlines()) for p in sources)
    writer.writerow([group, objects, text, data, bss, len(sources), lines])
