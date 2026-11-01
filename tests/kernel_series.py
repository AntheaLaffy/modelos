#!/usr/bin/env python3
"""Reconstruct the pinned fork by applying its real commits to pristine Linux."""
import hashlib
import json
from pathlib import Path
import subprocess as sp

base = '2ff600d29ee478d0a8d46ef8a58afb5e038fe692'  # v6.18.57
repo = Path('/workspaces/repository')
source = Path('/workspaces/src/linux-series')
pin = dict(line.split('=', 1) for line in (repo/'kernel/sources.env').read_text().splitlines()
           if line and not line.startswith('#'))
target = pin['LINUX_COMMIT']
sp.run(['git', 'clone', '--local', '--no-checkout', '/workspaces/src/linux', str(source)], check=True)

def git(*args):
    return sp.check_output(['git', '-C', str(source), *args], text=True).strip()

# A shallow cache can hide deletion commits. Deepen only this disposable clone.
while sp.call(['git', '-C', str(source), 'merge-base', '--is-ancestor', base, target]):
    frontier = (source/'.git/shallow').read_text() if (source/'.git/shallow').exists() else ''
    sp.run(['git', '-C', str(source), 'fetch', '--deepen=32', pin['LINUX_URL'], pin['LINUX_BRANCH']], check=True)
    after = (source/'.git/shallow').read_text() if (source/'.git/shallow').exists() else ''
    if after == frontier and sp.call(['git', '-C', str(source), 'merge-base', '--is-ancestor', base, target]):
        raise RuntimeError('Fork history cannot establish pinned v6.18.57 ancestry')
assert git('rev-parse', 'v6.18.57^{commit}') == base
sp.run(['git', '-C', str(source), 'checkout', '--detach', base], check=True)
assert not git('status', '--porcelain')
series = git('rev-list', '--reverse', f'{base}..{target}').splitlines()
assert series, 'No deletion/integration series found'
patches = source.parent/'linux-series-patches'
patches.mkdir()
records = []
previous = base
for index, commit in enumerate(series):
    assert git('show', '-s', '--format=%P', commit) == previous, 'Nonlinear source series needs owner review'
    patch = sp.check_output(['git', '-C', str(source), 'show', '--format=', '--binary', '--full-index', commit])
    path = patches/f'{index+1:04d}-{commit}.patch'
    path.write_bytes(patch)
    sp.run(['git', '-C', str(source), 'apply', '--index', '--whitespace=nowarn', str(path)], check=True)
    records.append(dict(commit=commit, subject=git('show', '-s', '--format=%s', commit),
                        patch_sha256=hashlib.sha256(patch).hexdigest()))
    previous = commit
tree = git('write-tree')
assert tree == git('rev-parse', target+'^{tree}'), 'Reconstructed source differs from pinned fork'
# The existing builder checks HEAD. The staged tree already equals this commit;
# checkout changes its identity without substituting a different source tree.
sp.run(['git', '-C', str(source), 'checkout', '--detach', target], check=True)
assert not git('status', '--porcelain')
out = repo/'docs/test-results/evidence/kernel-series.json'
out.write_text(json.dumps(dict(base=base, fork=pin['LINUX_URL'], branch=pin['LINUX_BRANCH'],
                              target=target, reconstructed_tree=tree, series=records,
                              pass_criterion='Every commit applies; final tree equals fork pin; build/static/KVM checks follow',
                              source=str(source), **{'pass': True}), indent=2)+'\n')
print('KERNEL_SERIES_RECONSTRUCTED', len(series), tree)
